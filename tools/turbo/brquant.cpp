// BlackRiver Turbo quantizer for DeepSeek-V4.1-Flash on Strix Halo.
//
// Reads the lossless native MXFP4 expert shards, decodes each routed expert
// with ggml's reference decoders, requantizes it to the precision chosen by
// tools/turbo/plan_recipe.py with llama.cpp's ggml quantizers, and writes a
// new 9-shard GGUF split whose dense shard is the untouched native shard.
//
//   brquant measure --source DIR --types IQ2_XS,IQ2_XXS --layers 0,8 --experts 8
//                   --threads 8 --out analysis.json
//   brquant build   --source DIR --out DIR --plan plan.json --threads 12
//
// The engine binds per-layer expert types (gate/up share one type, down may
// differ), so a plan is one (gate_up, down) pair per layer. All 384 experts
// of every layer are written: precision is mixed, experts are never pruned.
#include <ggml.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {


constexpr uint32_t kGgufMagic = 0x46554747u;
constexpr uint64_t kAlign = 4096;

struct Kv {
  std::string key;
  uint32_t type = 0;
  std::vector<uint8_t> value;
};

struct Tensor {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type = 0;
  uint64_t rel_off = 0;
  uint64_t bytes = 0;
};

uint64_t TensorBytes(const Tensor& t);

struct Shard {
  std::string path;
  uint64_t file_size = 0;
  uint32_t version = 3;
  std::vector<Kv> kvs;
  std::vector<Tensor> tensors;
  uint64_t data_start = 0;
  uint64_t alignment = 32;  // GGUF default when general.alignment is absent
};

[[noreturn]] void Die(const std::string& m) {
  std::fprintf(stderr, "brquant: %s\n", m.c_str());
  std::exit(1);
}

void WriteU32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
void WriteU64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
void WriteStr(std::vector<uint8_t>& b, const std::string& s) {
  WriteU64(b, s.size());
  b.insert(b.end(), s.begin(), s.end());
}

bool ReadExact(FILE* f, void* dst, size_t n) {
  return n == 0 || std::fread(dst, 1, n, f) == n;
}

bool ReadValue(FILE* f, uint32_t type, std::vector<uint8_t>* raw, int depth = 0) {
  auto scalar = [&](size_t n) {
    if (raw) raw->resize(n);
    std::vector<uint8_t> tmp(n);
    if (!ReadExact(f, tmp.data(), n)) return false;
    if (raw) *raw = tmp;
    return true;
  };
  switch (type) {
    case 0: case 1: case 7: return scalar(1);
    case 2: case 3: return scalar(2);
    case 4: case 5: case 6: return scalar(4);
    case 10: case 11: case 12: return scalar(8);
    case 8: {
      uint64_t len = 0;
      if (!ReadExact(f, &len, 8)) return false;
      if (raw) {
        WriteU64(*raw, len);
        size_t at = raw->size();
        raw->resize(at + len);
        return ReadExact(f, raw->data() + at, len);
      }
      int64_t cur = ftello(f);
      return fseeko(f, (off_t)len, SEEK_CUR) == 0 || (cur >= 0 && false);
    }
    case 9: {
      uint32_t et = 0;
      uint64_t count = 0;
      if (!ReadExact(f, &et, 4) || !ReadExact(f, &count, 8)) return false;
      if (raw) {
        WriteU32(*raw, et);
        WriteU64(*raw, count);
      }
      if (depth >= 4) return false;
      for (uint64_t i = 0; i < count; ++i) {
        if (et == 8) {
          uint64_t len = 0;
          if (!ReadExact(f, &len, 8)) return false;
          if (raw) {
            WriteU64(*raw, len);
            size_t at = raw->size();
            raw->resize(at + len);
            if (!ReadExact(f, raw->data() + at, len)) return false;
          } else if (fseeko(f, (off_t)len, SEEK_CUR) != 0) {
            return false;
          }
        } else if (et == 9) {
          if (!ReadValue(f, 9, raw, depth + 1)) return false;
        } else {
          size_t sz = 0;
          switch (et) {
            case 0: case 1: case 7: sz = 1; break;
            case 2: case 3: sz = 2; break;
            case 4: case 5: case 6: sz = 4; break;
            case 10: case 11: case 12: sz = 8; break;
            default: return false;
          }
          if (raw) {
            size_t at = raw->size();
            raw->resize(at + sz);
            if (!ReadExact(f, raw->data() + at, sz)) return false;
          } else if (fseeko(f, (off_t)sz, SEEK_CUR) != 0) {
            return false;
          }
        }
      }
      return true;
    }
    default:
      return false;
  }
}

uint64_t AlignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

Shard ReadShard(const std::string& path) {
  Shard sh;
  sh.path = path;
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) Die("cannot stat " + path);
  sh.file_size = (uint64_t)st.st_size;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) Die("cannot open " + path);
  uint32_t magic = 0, ver = 0;
  uint64_t nt = 0, nkv = 0;
  if (!ReadExact(f, &magic, 4) || !ReadExact(f, &ver, 4) ||
      !ReadExact(f, &nt, 8) || !ReadExact(f, &nkv, 8) || magic != kGgufMagic)
    Die("bad GGUF header: " + path);
  sh.version = ver;
  for (uint64_t i = 0; i < nkv; ++i) {
    Kv kv;
    uint64_t len = 0;
    if (!ReadExact(f, &len, 8) || len > (1u << 20)) Die("bad GGUF key");
    kv.key.resize((size_t)len);
    if (!ReadExact(f, kv.key.data(), (size_t)len)) Die("truncated GGUF key");
    if (!ReadExact(f, &kv.type, 4) || !ReadValue(f, kv.type, &kv.value))
      Die("bad GGUF metadata value in " + path);
    if (kv.key == "general.alignment" && kv.type == 4 && kv.value.size() == 4) {
      uint32_t a = 0;
      std::memcpy(&a, kv.value.data(), 4);
      if (a && (a & (a - 1)) == 0) sh.alignment = a;
    }
    sh.kvs.push_back(std::move(kv));
  }
  for (uint64_t i = 0; i < nt; ++i) {
    Tensor t;
    uint64_t len = 0;
    if (!ReadExact(f, &len, 8) || len > (1u << 20)) Die("bad tensor name");
    t.name.resize((size_t)len);
    if (!ReadExact(f, t.name.data(), (size_t)len)) Die("truncated tensor name");
    uint32_t nd = 0;
    if (!ReadExact(f, &nd, 4) || nd > 8) Die("bad tensor dims");
    t.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d)
      if (!ReadExact(f, &t.dims[d], 8)) Die("truncated dims");
    if (!ReadExact(f, &t.type, 4) || !ReadExact(f, &t.rel_off, 8))
      Die("truncated tensor info");
    t.bytes = TensorBytes(t);
    sh.tensors.push_back(std::move(t));
  }
  long end = ftello(f);
  if (end < 0) Die("ftello failed");
  sh.data_start = AlignUp((uint64_t)end, sh.alignment);
  std::fclose(f);
  return sh;
}

std::vector<Shard> ReadSplit(const std::string& dir) {
  std::vector<std::string> paths;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file() && e.path().extension() == ".gguf")
      paths.push_back(e.path().string());
  }
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) Die("no .gguf shards in " + dir);
  std::vector<Shard> out;
  for (const auto& p : paths) out.push_back(ReadShard(p));
  return out;
}

uint64_t TensorBytes(const Tensor& t) {
  if (t.dims.empty()) Die("tensor with no dims: " + t.name);
  auto* tr = ggml_get_type_traits((ggml_type)t.type);
  if (!tr) Die("unknown GGUF type for " + t.name);
  const int64_t ne0 = (int64_t)t.dims[0];
  if (ggml_row_size((ggml_type)t.type, ne0) == 0) Die("bad row type");
  uint64_t rows = 1;
  for (size_t i = 1; i < t.dims.size(); ++i) rows *= t.dims[i];
  return (uint64_t)ggml_row_size((ggml_type)t.type, ne0) * rows;
}

struct Types {
  static int FromName(const std::string& n) {
    if (n == "MXFP4") return GGML_TYPE_MXFP4;
    if (n == "IQ3_XXS") return GGML_TYPE_IQ3_XXS;
    if (n == "IQ2_XS") return GGML_TYPE_IQ2_XS;
    if (n == "IQ2_XXS") return GGML_TYPE_IQ2_XXS;
    if (n == "IQ2_S") return GGML_TYPE_IQ2_S;
    if (n == "IQ1_M") return GGML_TYPE_IQ1_M;
    if (n == "IQ1_S") return GGML_TYPE_IQ1_S;
    return -1;
  }
  static const char* Name(int t) {
    switch (t) {
      case GGML_TYPE_MXFP4: return "MXFP4";
      case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
      case GGML_TYPE_IQ2_XS: return "IQ2_XS";
      case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
      case GGML_TYPE_IQ2_S: return "IQ2_S";
      case GGML_TYPE_IQ1_M: return "IQ1_M";
      case GGML_TYPE_IQ1_S: return "IQ1_S";
      default: return "UNKNOWN";
    }
  }
  static bool GateUpOk(int t) {
    return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_IQ1_S ||
           t == GGML_TYPE_IQ1_M || t == GGML_TYPE_IQ2_XXS ||
           t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S;
  }
  static bool DownOk(int t) { return GateUpOk(t) || t == GGML_TYPE_IQ3_XXS; }
};

int ParseJsonInt(const std::string& s, const std::string& key, size_t from);

// Activation-based importance matrix captured from calibration decode
// (DS41_IMATRIX_DUMP=path.json). gate[layer][dim] weights routed gate/up input
// columns; down[layer][ff] weights routed down input columns. Rows are
// normalised to mean 1 so the ggml quantizers see comparable scales.
struct Imatrix {
  std::vector<std::vector<float>> gate, down;
  bool loaded = false;
  const std::vector<float>* Get(int layer, int kind, uint64_t cols) const {
    if (!loaded || layer < 0) return nullptr;
    const auto& rows = kind == 1 ? down : gate;
    if ((size_t)layer >= rows.size()) return nullptr;
    const auto& v = rows[(size_t)layer];
    return v.size() == cols ? &v : nullptr;
  }
};

Imatrix LoadImatrix(const std::string& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open imatrix " + path);
  std::string s((std::istreambuf_iterator<char>(in)),
                std::istreambuf_iterator<char>());
  int layers = ParseJsonInt(s, "layers", 0);
  int dim = ParseJsonInt(s, "dim", 0);
  int ff = ParseJsonInt(s, "ff", 0);
  if (layers <= 0 || dim <= 0 || ff <= 0)
    Die("imatrix: missing layers/dim/ff header");
  const auto parse = [&](const char* key, int width) {
    std::vector<std::vector<float>> rows;
    const std::string k = std::string("\"") + key + "\"";
    const size_t at = s.find(k);
    if (at == std::string::npos) Die("imatrix: missing " + std::string(key));
    size_t p = s.find('[', at + k.size());
    if (p == std::string::npos) Die("imatrix: bad " + std::string(key));
    const char* c = s.c_str() + p;
    const char* end = s.c_str() + s.size();
    const size_t want = (size_t)layers * width;
    std::vector<float> flat;
    flat.reserve(want);
    while (c < end && flat.size() < want) {
      if ((*c >= '0' && *c <= '9') || *c == '-' || *c == '+' || *c == '.') {
        char* next = nullptr;
        const float v = std::strtof(c, &next);
        if (next == c) { ++c; continue; }
        flat.push_back(v);
        c = next;
      } else {
        ++c;
      }
    }
    if (flat.size() != want)
      Die("imatrix: truncated " + std::string(key));
    rows.resize((size_t)layers);
    for (int l = 0; l < layers; ++l) {
      auto& row = rows[(size_t)l];
      row.assign(flat.begin() + (size_t)l * width,
                 flat.begin() + (size_t)(l + 1) * width);
      double mean = 0.0;
      int count = 0;
      for (float& v : row) {
        if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
        mean += v;
        ++count;
      }
      mean = count ? mean / count : 0.0;
      if (mean > 0.0) {
        for (float& v : row) v = std::max(1e-4f, (float)(v / mean));
      } else {
        std::fill(row.begin(), row.end(), 1.0f);
      }
    }
    return rows;
  };
  Imatrix m;
  m.gate = parse("gate", dim);
  m.down = parse("down", ff);
  m.loaded = true;
  return m;
}

struct TensorLoc {
  const Shard* shard = nullptr;
  const Tensor* tensor = nullptr;
  int layer = -1;
  int proj = -1;  // 0 gate/up, 1 down
};

int LayerOf(const std::string& name) {
  int l = -1;
  if (std::sscanf(name.c_str(), "blk.%d.", &l) == 1) return l;
  return -1;
}
int ProjOf(const std::string& name) {
  if (name.find("ffn_gate_exps") != std::string::npos ||
      name.find("ffn_up_exps") != std::string::npos)
    return 0;
  if (name.find("ffn_down_exps") != std::string::npos) return 1;
  return -1;
}

// Reads bytes from fd at offset; loops on short reads.
void PreadAll(int fd, void* dst, size_t n, uint64_t off) {
  uint8_t* p = (uint8_t*)dst;
  size_t got = 0;
  while (got < n) {
    ssize_t k = pread(fd, p + got, n - got, (off_t)(off + got));
    if (k <= 0) {
      if (k < 0 && errno == EINTR) continue;
      Die("pread failed: " + std::string(std::strerror(errno)));
    }
    got += (size_t)k;
  }
}
void PwriteAll(int fd, const void* src, size_t n, uint64_t off) {
  const uint8_t* p = (const uint8_t*)src;
  size_t put = 0;
  while (put < n) {
    ssize_t k = pwrite(fd, p + put, n - put, (off_t)(off + put));
    if (k <= 0) {
      if (k < 0 && errno == EINTR) continue;
      Die("pwrite failed: " + std::string(std::strerror(errno)));
    }
    put += (size_t)k;
  }
}

// Decodes one native MXFP4 expert to float [rows*cols].
void DecodeMxfp4(const uint8_t* src, float* dst, uint64_t n) {
  auto* tr = ggml_get_type_traits(GGML_TYPE_MXFP4);
  if (!tr || !tr->to_float) Die("ggml MXFP4 decoder unavailable");
  tr->to_float(src, dst, (int64_t)n);
}

void DecodeType(int type, const uint8_t* src, float* dst, uint64_t n) {
  auto* tr = ggml_get_type_traits((ggml_type)type);
  if (!tr || !tr->to_float) Die("ggml decoder unavailable for type");
  tr->to_float(src, dst, (int64_t)n);
}

std::string Basename(const std::string& p) { return fs::path(p).filename().string(); }

struct PlanEntry {
  int gate_up = GGML_TYPE_IQ2_XXS;
  int down = GGML_TYPE_IQ3_XXS;
};

int ParseJsonInt(const std::string& s, const std::string& key, size_t from) {
  std::regex re("\"" + key + "\"\\s*:\\s*([0-9]+)");
  std::smatch m;
  if (!std::regex_search(s.begin() + from, s.end(), m, re)) return -1;
  return std::stoi(m[1].str());
}
std::string ParseJsonStr(const std::string& s, const std::string& key, size_t from) {
  std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
  std::smatch m;
  if (!std::regex_search(s.begin() + from, s.end(), m, re)) return "";
  return m[1].str();
}

// Refuses to start writing a checkpoint when the target filesystem cannot
// hold the planned expert shards plus a safety margin; existing checkpoints
// are never deleted to make room.
void RequireDiskFor(const std::string& out_dir,
                    const std::vector<Shard>& source,
                    const std::map<int, PlanEntry>& plan) {
  uint64_t planned = 0;
  for (size_t si = 1; si < source.size(); ++si)
    for (const Tensor& t : source[si].tensors) {
      int layer = LayerOf(t.name), proj = ProjOf(t.name);
      auto it = plan.find(layer);
      if (it == plan.end()) continue;
      int nt = proj == 0 ? it->second.gate_up : it->second.down;
      uint64_t rows = 1;
      for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
      planned += (uint64_t)ggml_row_size((ggml_type)nt, (int64_t)t.dims[0]) * rows;
    }
  std::error_code ec;
  fs::path p = fs::absolute(out_dir, ec);
  while (!p.empty() && !fs::exists(p, ec) && p.has_parent_path()) p = p.parent_path();
  const auto sp = fs::space(p, ec);
  if (ec) return;
  const uint64_t margin = std::max<uint64_t>(8ull << 30, planned / 10);
  if (sp.available < planned + margin) {
    char msg[512];
    std::snprintf(msg, sizeof msg,
                  "insufficient disk space for %s: need %.1f GiB (%.1f planned + %.1f safety), only %.1f GiB free; existing models are left untouched",
                  out_dir.c_str(), (double)(planned + margin) / (1ull << 30),
                  (double)planned / (1ull << 30), (double)margin / (1ull << 30),
                  (double)sp.available / (1ull << 30));
    Die(msg);
  }
}

std::map<int, PlanEntry> ReadPlan(const std::string& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open plan " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  std::map<int, PlanEntry> plan;
  size_t pos = 0;
  while (true) {
    size_t at = s.find("{", pos);
    if (at == std::string::npos) break;
    size_t end = s.find("}", at);
    if (end == std::string::npos) break;
    std::string obj = s.substr(at, end - at + 1);
    int layer = ParseJsonInt(obj, "layer", 0);
    if (layer >= 0 && layer < 40) {
      PlanEntry e;
      std::string gu = ParseJsonStr(obj, "gate_up", 0);
      std::string dn = ParseJsonStr(obj, "down", 0);
      int tgu = Types::FromName(gu), tdn = Types::FromName(dn);
      if (tgu < 0 || !Types::GateUpOk(tgu))
        Die("invalid gate_up type in plan for layer " + std::to_string(layer));
      if (tdn < 0 || !Types::DownOk(tdn))
        Die("invalid down type in plan for layer " + std::to_string(layer));
      e.gate_up = tgu;
      e.down = tdn;
      plan[layer] = e;
    }
    pos = end + 1;
  }
  if (plan.empty()) Die("plan has no layers: " + path);
  return plan;
}

struct LocMap {
  std::vector<TensorLoc> locs;
  const TensorLoc* Find(const std::string& name) const {
    for (const auto& l : locs)
      if (l.tensor->name == name) return &l;
    return nullptr;
  }
};

LocMap BuildLocMap(const std::vector<Shard>& shards) {
  LocMap m;
  for (const auto& sh : shards)
    for (const auto& t : sh.tensors) {
      int l = LayerOf(t.name), p = ProjOf(t.name);
      if (l >= 0 && p >= 0) m.locs.push_back({&sh, &t, l, p});
    }
  return m;
}

// --------------------------- measure ---------------------------------------

int CmdMeasure(int argc, char** argv) {
  std::string source, out_path, types_arg = "IQ2_XS,IQ2_XXS,IQ1_S", layers_arg,
      imatrix_path;
  int experts = 8, threads = 8;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--source") source = next();
    else if (a == "--types") types_arg = next();
    else if (a == "--layers") layers_arg = next();
    else if (a == "--experts") experts = std::atoi(next().c_str());
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--out") out_path = next();
    else if (a == "--imatrix") imatrix_path = next();
    else Die("measure: bad argument " + a);
  }
  if (source.empty() || out_path.empty()) Die("measure: --source and --out required");
  std::vector<int> types;
  {
    std::stringstream ss(types_arg);
    std::string it;
    while (std::getline(ss, it, ',')) {
      int t = Types::FromName(it);
      if (t < 0) Die("measure: bad type " + it);
      types.push_back(t);
    }
  }
  std::vector<int> layers;
  if (layers_arg.empty()) {
    for (int l = 0; l < 40; ++l) layers.push_back(l);
  } else {
    std::stringstream ss(layers_arg);
    std::string it;
    while (std::getline(ss, it, ',')) layers.push_back(std::atoi(it.c_str()));
  }
  Imatrix imx;
  if (!imatrix_path.empty()) imx = LoadImatrix(imatrix_path);
  auto shards = ReadSplit(source);
  auto locs = BuildLocMap(shards);
  for (int t : types) ggml_quantize_init((ggml_type)t);
  ggml_quantize_init(GGML_TYPE_MXFP4);

  struct Result {
    int layer, proj, type;
    double rel_rmse;
    double energy;
    uint64_t bytes_per_expert;
    double quant_ms;
    std::vector<double> per_expert;
  };
  std::vector<Result> results;
  std::mutex mu;
  std::atomic<size_t> next(0);
  struct Task {
    int layer, proj, type;
  };
  // proj: 0 gate, 1 up, 2 down (gate and up share one type in the engine;
  // the planner averages both projections).
  std::vector<Task> tasks;
  for (int l : layers)
    for (int p = 0; p < 3; ++p)
      for (int t : types) tasks.push_back({l, p, t});
  std::vector<const TensorLoc*> chosen;
  chosen.reserve(tasks.size());
  for (const auto& tk : tasks) {
    const char* base = tk.proj == 0 ? "ffn_gate_exps"
                      : tk.proj == 1 ? "ffn_up_exps"
                                     : "ffn_down_exps";
    std::string name = "blk." + std::to_string(tk.layer) + "." + base + ".weight";
    const auto* loc = locs.Find(name);
    if (!loc) Die("measure: tensor missing " + name);
    chosen.push_back(loc);
  }
  auto worker = [&]() {
    std::vector<uint8_t> in;
    std::vector<float> f, g;
    std::vector<uint8_t> q;
    std::vector<float> im;
    while (true) {
      size_t i = next.fetch_add(1);
      if (i >= tasks.size()) break;
      const Task& tk = tasks[i];
      const TensorLoc* loc = chosen[i];
      const Tensor& t = *loc->tensor;
      const uint64_t cols = t.dims[0], rows = t.dims[1], ne = t.dims[2];
      const uint64_t n = cols * rows;
      const uint64_t src_per = TensorBytes(Tensor{t.name, t.dims, t.type, 0, 0}) / ne;
      const auto* stt = ggml_get_type_traits((ggml_type)tk.type);
      if (!stt) Die("measure: no traits");
      const uint64_t out_row = (uint64_t)ggml_row_size((ggml_type)tk.type, (int64_t)cols);
      const uint64_t out_per = out_row * rows;
      if (in.size() < src_per) in.resize(src_per);
      if (f.size() < n) f.resize(n);
      if (g.size() < n) g.resize(n);
      if (q.size() < out_per) q.resize(out_per);
      if (im.size() < cols) im.assign(cols, 1.0f);
      const auto* impv = imx.Get(tk.layer, tk.proj == 2 ? 1 : 0, cols);
      const float* imp = impv ? impv->data() : im.data();
      int fd = open(loc->shard->path.c_str(), O_RDONLY);
      if (fd < 0) Die("measure: open source failed");
      double sse = 0, energy = 0, qms = 0;
      std::vector<double> per;
      for (int s = 0; s < experts; ++s) {
        uint64_t e = (uint64_t)((double)s * (ne - 1) / std::max(1, experts - 1));
        if (experts == ne) e = s;
        PreadAll(fd, in.data(), src_per,
                 loc->shard->data_start + t.rel_off + e * src_per);
        DecodeMxfp4(in.data(), f.data(), n);
        if (tk.type == GGML_TYPE_MXFP4) {
          std::memcpy(q.data(), in.data(), src_per);
        } else {
          auto t0 = std::chrono::steady_clock::now();
          size_t wrote = ggml_quantize_chunk((ggml_type)tk.type, f.data(), q.data(),
                                             0, (int64_t)rows, (int64_t)cols, imp);
          auto t1 = std::chrono::steady_clock::now();
          qms += std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (wrote != out_per) Die("measure: quantize size mismatch");
        }
        DecodeType(tk.type, q.data(), g.data(), n);
        double es = 0, ee = 0;
        for (uint64_t j = 0; j < n; ++j) {
          double d = (double)f[j] - (double)g[j];
          es += d * d;
          ee += (double)f[j] * (double)f[j];
        }
        sse += es;
        energy += ee;
        per.push_back(ee > 0 ? std::sqrt(es / ee) : 0.0);
      }
      close(fd);
      Result r{tk.layer, tk.proj, tk.type,
               energy > 0 ? std::sqrt(sse / energy) : 0.0, energy, out_per,
               qms / std::max(1, experts), std::move(per)};
      std::lock_guard<std::mutex> lock(mu);
      results.push_back(std::move(r));
      std::fprintf(stderr, "measure layer %d %s %s rel_rmse %.6f\n",
                   tk.layer,
                   tk.proj == 0 ? "gate" : tk.proj == 1 ? "up" : "down",
                   Types::Name(tk.type), results.back().rel_rmse);
    }
  };
  std::vector<std::thread> pool;
  for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back(worker);
  for (auto& th : pool) th.join();
  std::sort(results.begin(), results.end(), [](const Result& a, const Result& b) {
    if (a.layer != b.layer) return a.layer < b.layer;
    if (a.proj != b.proj) return a.proj < b.proj;
    return a.type < b.type;
  });
  std::ofstream o(out_path);
  o << "{\n  \"schema\": \"deepriver-turbo-measure-v1\",\n"
    << "  \"experts_sampled\": " << experts << ",\n  \"results\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    o << "    {\"layer\": " << r.layer << ", \"projection\": \""
      << (r.proj == 0 ? "gate" : r.proj == 1 ? "up" : "down") << "\", \"type\": \""
      << Types::Name(r.type) << "\", \"rel_rmse\": " << r.rel_rmse
      << ", \"energy\": " << r.energy << ", \"bytes_per_expert\": "
      << r.bytes_per_expert << ", \"quant_ms\": " << r.quant_ms
      << ", \"per_expert\": [";
    for (size_t j = 0; j < r.per_expert.size(); ++j)
      o << (j ? "," : "") << r.per_expert[j];
    o << "]}" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  o << "  ]\n}\n";
  std::printf("measure: wrote %s (%zu rows)\n", out_path.c_str(), results.size());
  return 0;
}

// ----------------------------- build ---------------------------------------

bool WriteShardHeader(FILE* f, const Shard& src, const std::vector<Tensor>& tensors,
                      const std::string& name, uint32_t split_no, uint32_t split_count,
                      uint64_t* data_start) {
  std::vector<uint8_t> h;
  WriteU32(h, kGgufMagic);
  WriteU32(h, src.version);
  // count non-expert tensors and copy split.tensors.count unchanged
  WriteU64(h, tensors.size());
  std::vector<Kv> kvs = src.kvs;
  for (auto& kv : kvs)
    if (kv.key == "general.name") {
      kv.type = 8;
      kv.value.clear();
      std::vector<uint8_t> tmp;
      WriteStr(tmp, name);
      kv.value = tmp;
    }
  WriteU64(h, kvs.size());
  for (const auto& kv : kvs) {
    WriteStr(h, kv.key);
    WriteU32(h, kv.type);
    h.insert(h.end(), kv.value.begin(), kv.value.end());
  }
  for (const auto& t : tensors) {
    WriteStr(h, t.name);
    WriteU32(h, (uint32_t)t.dims.size());
    for (uint64_t d : t.dims) WriteU64(h, d);
    WriteU32(h, t.type);
    WriteU64(h, t.rel_off);
  }
  uint64_t ds = AlignUp(h.size(), src.alignment);
  std::vector<uint8_t> pad((size_t)(ds - h.size()), 0);
  if (std::fwrite(h.data(), 1, h.size(), f) != h.size()) return false;
  if (!pad.empty() && std::fwrite(pad.data(), 1, pad.size(), f) != pad.size())
    return false;
  *data_start = ds;
  return true;
}

int CmdBuild(int argc, char** argv) {
  std::string source, out_dir, plan_path, imatrix_path;
  int threads = 12;
  bool force = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--source") source = next();
    else if (a == "--out") out_dir = next();
    else if (a == "--plan") plan_path = next();
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--imatrix") imatrix_path = next();
    else if (a == "--force") force = true;
    else Die("build: bad argument " + a);
  }
  if (source.empty() || out_dir.empty() || plan_path.empty())
    Die("build: --source --out --plan required");
  auto plan = ReadPlan(plan_path);
  Imatrix imx;
  if (!imatrix_path.empty()) imx = LoadImatrix(imatrix_path);
  auto shards = ReadSplit(source);
  if (shards.size() < 2) Die("build: expected split shards");
  RequireDiskFor(out_dir, shards, plan);
  fs::create_directories(out_dir);
  for (int t : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                GGML_TYPE_MXFP4})
    ggml_quantize_init((ggml_type)t);

  // Output names follow the source split's prefix/count.
  std::string first_name = Basename(shards[0].path);
  size_t pos = first_name.find("-00001-of-");
  if (pos == std::string::npos) Die("build: cannot derive split naming from " + first_name);
  std::string suffix = first_name.substr(pos + 10);  // "00009.gguf"
  std::string out_prefix = "DeepSeek-V4.1-Flash-1214-Turbo";
  const int n_shards = (int)shards.size();

  // Dense shard 1: hardlink the native shard unchanged (saves 10 GiB and
  // guarantees the dense/router/norm/embed precision is bit-identical).
  {
    std::string dst = out_dir + "/" + out_prefix + "-00001-of-" + suffix;
    std::error_code ec;
    if (fs::exists(dst)) {
      if (!force) Die("build: output exists (use --force): " + dst);
      fs::remove(dst);
    }
    fs::create_hard_link(shards[0].path, dst, ec);
    if (ec) {
      // Fallback copy if hardlinks are not supported.
      fs::copy_file(shards[0].path, dst, fs::copy_options::overwrite_existing);
    }
  }

  struct SummaryLayer {
    int layer; int gate_up; int down;
  };
  std::vector<SummaryLayer> summary;
  uint64_t total_out_bytes = 0;
  for (uint64_t si = 1; si < shards.size(); ++si) {
    const Shard& src = shards[si];
    std::string out_path =
        out_dir + "/" + out_prefix + "-" + [&]() {
          char buf[32];
          std::snprintf(buf, sizeof buf, "%05llu", (unsigned long long)(si + 1));
          return std::string(buf);
        }() + "-of-" + suffix;
    if (fs::exists(out_path)) {
      if (!force) Die("build: output exists (use --force): " + out_path);
    }
    std::string part = out_path + ".part";
    std::vector<Tensor> tensors = src.tensors;
    uint64_t cursor = 0;
    for (auto& t : tensors) {
      int layer = LayerOf(t.name), proj = ProjOf(t.name);
      if (layer < 0 || proj < 0) Die("build: unexpected tensor in expert shard: " + t.name);
      auto it = plan.find(layer);
      if (it == plan.end()) Die("build: plan missing layer " + std::to_string(layer));
      int nt = proj == 0 ? it->second.gate_up : it->second.down;
      if (proj == 0 && !Types::GateUpOk(nt)) Die("build: gate/up type not supported");
      if (proj == 1 && !Types::DownOk(nt)) Die("build: down type not supported");
      t.type = (uint32_t)nt;
      const int64_t ne0 = (int64_t)t.dims[0];
      uint64_t rows = 1;
      for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
      uint64_t out_bytes = (uint64_t)ggml_row_size((ggml_type)t.type, ne0) * rows;
      cursor = AlignUp(cursor, kAlign);
      t.rel_off = cursor;
      t.bytes = out_bytes;
      cursor += out_bytes;
    }
    FILE* f = std::fopen(part.c_str(), "wb+");
    if (!f) Die("build: cannot create " + part);
    uint64_t data_start = 0;
    if (!WriteShardHeader(f, src, tensors, "DeepSeek-V4.1-Flash-1214-Turbo",
                          (uint32_t)(si),
                          (uint32_t)n_shards, &data_start))
      Die("build: write header failed");
    if (ftruncate(fileno(f), (off_t)(data_start + cursor)) != 0)
      Die("build: ftruncate failed");
    std::fclose(f);
    int out_fd = open(part.c_str(), O_RDWR);
    if (out_fd < 0) Die("build: reopen failed");

    struct Work {
      const Tensor* src_t;
      const Tensor* out_t;
    };
    std::vector<Work> works;
    std::vector<int> fd_cache;
    for (size_t i = 0; i < src.tensors.size(); ++i) {
      works.push_back({&src.tensors[i], &tensors[i]});
      int layer = LayerOf(src.tensors[i].name);
      int proj = ProjOf(src.tensors[i].name);
      summary.push_back({layer, plan[layer].gate_up, plan[layer].down});
    }
    // Deduplicate summary entries added per tensor.
    // (summary is rebuilt below cleanly)
    std::atomic<size_t> next(0);
    std::atomic<uint64_t> done_bytes(0);
    const uint64_t total_work = works.size() * (uint64_t)works[0].src_t->dims[2];
    int in_fd = open(src.path.c_str(), O_RDONLY);
    if (in_fd < 0) Die("build: open source failed");
    auto worker = [&]() {
      std::vector<uint8_t> in;
      std::vector<float> f, g, im;
      std::vector<uint8_t> q;
      while (true) {
        size_t w = next.fetch_add(1);
        if (w >= works.size() * 384) break;
        const Work& wk = works[w / 384];
        const uint32_t expert = (uint32_t)(w % 384);
        const Tensor& st = *wk.src_t;
        const Tensor& ot = *wk.out_t;
        const uint64_t cols = st.dims[0], rows = st.dims[1], ne = st.dims[2];
        if (ne != 384) Die("build: expected 384 experts");
        const uint64_t src_row = (uint64_t)ggml_row_size(GGML_TYPE_MXFP4, (int64_t)cols);
        const uint64_t src_per = src_row * rows;
        const uint64_t out_row = (uint64_t)ggml_row_size((ggml_type)ot.type, (int64_t)cols);
        const uint64_t out_per = out_row * rows;
        if (in.size() < src_per) in.resize(src_per);
        if (q.size() < std::max(out_per, src_per)) q.resize(std::max(out_per, src_per));
        PreadAll(in_fd, in.data(), src_per,
                 src.data_start + st.rel_off + (uint64_t)expert * src_per);
        const void* write_src = in.data();
        size_t write_len = src_per;
        if (ot.type == GGML_TYPE_MXFP4) {
          write_len = src_per;
          write_src = in.data();
        } else {
          if (f.size() < cols * rows) f.resize(cols * rows);
          if (im.size() < cols) im.assign(cols, 1.0f);
          const auto* impv = imx.Get(LayerOf(st.name), ProjOf(st.name) == 1 ? 1 : 0, cols);
          const float* imp = impv ? impv->data() : im.data();
          DecodeMxfp4(in.data(), f.data(), cols * rows);
          size_t wrote = ggml_quantize_chunk((ggml_type)ot.type, f.data(), q.data(),
                                             0, (int64_t)rows, (int64_t)cols,
                                             imp);
          if (wrote != out_per) Die("build: quantize size mismatch");
          write_src = q.data();
          write_len = out_per;
        }
        PwriteAll(out_fd, write_src, write_len,
                  data_start + ot.rel_off + (uint64_t)expert * out_per);
        done_bytes.fetch_add(write_len);
      }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    close(in_fd);
    fsync(out_fd);
    close(out_fd);
    if (std::rename(part.c_str(), out_path.c_str()) != 0)
      Die("build: rename failed for " + out_path);
    total_out_bytes += data_start + cursor;
    std::printf("build: wrote %s (%.2f GB)\n", out_path.c_str(),
                (double)(data_start + cursor) / 1e9);
    std::fflush(stdout);
  }
  // Deduplicate summary layers.
  std::map<int, PlanEntry> layer_plan;
  for (const auto& s : summary) layer_plan[s.layer] = {s.gate_up, s.down};
  {
    std::ofstream m(out_dir + "/turbo-manifest.json");
    m << "{\n  \"schema\": \"deepriver-turbo-manifest-v1\",\n"
      << "  \"name\": \"DeepRiver-V4.1-Flash-Turbo\",\n"
      << "  \"source\": \"" << source << "\",\n"
      << "  \"dense\": \"native MXFP8/BF16/F32 shard hardlinked unchanged\",\n"
      << "  \"expert_types\": [\n";
    size_t k = 0;
    for (const auto& [layer, e] : layer_plan) {
      m << "    {\"layer\": " << layer << ", \"gate_up\": \""
        << Types::Name(e.gate_up) << "\", \"down\": \"" << Types::Name(e.down)
        << "\"}" << (++k < layer_plan.size() ? "," : "") << "\n";
    }
    m << "  ]\n}\n";
  }
  std::printf("build: complete, %d layers, output expert shards %.2f GB\n",
              (int)layer_plan.size(), total_out_bytes / 1e9);
  return 0;
}


// --------------------------- assemble --------------------------------------
// Builds a complete Turbo split without re-quantizing tensors that already
// exist at the planned type in a reference mixed checkpoint (expert tensors
// are copied byte for byte), copies native MXFP4 tensors when the plan keeps
// MXFP4, and runs brquant only for the planned tensors whose type differs.
int CmdAssemble(int argc, char** argv) {
  std::string native_dir, mixed_dir, out_dir, plan_path, only_arg, imatrix_path;
  int threads = 16;
  bool force = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--native") native_dir = next();
    else if (a == "--mixed") mixed_dir = next();
    else if (a == "--out") out_dir = next();
    else if (a == "--plan") plan_path = next();
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--only") only_arg = next();
    else if (a == "--imatrix") imatrix_path = next();
    else if (a == "--force") force = true;
    else Die("assemble: bad argument " + a);
  }
  if (native_dir.empty() || mixed_dir.empty() || out_dir.empty() || plan_path.empty())
    Die("assemble: --native --mixed --out --plan required");
  auto plan = ReadPlan(plan_path);
  Imatrix imx;
  if (!imatrix_path.empty()) imx = LoadImatrix(imatrix_path);
  std::set<uint32_t> only;
  if (!only_arg.empty()) {
    std::stringstream ss(only_arg);
    std::string it;
    while (std::getline(ss, it, ',')) only.insert((uint32_t)std::atoi(it.c_str()));
  }
  auto native = ReadSplit(native_dir);
  auto mixed = ReadSplit(mixed_dir);
  RequireDiskFor(out_dir, native, plan);
  fs::create_directories(out_dir);
  for (int t : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS,
                GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                GGML_TYPE_MXFP4})
    ggml_quantize_init((ggml_type)t);

  std::map<std::string, const Tensor*> mixed_tensors;
  std::map<std::string, const Shard*> mixed_shard;
  for (const auto& sh : mixed)
    for (const auto& t : sh.tensors) {
      mixed_tensors[t.name] = &t;
      mixed_shard[t.name] = &sh;
    }
  // Native shards are 5 layers per expert shard in this conversion.
  const std::string out_prefix = "DeepSeek-V4.1-Flash-1214-Turbo";
  const int n_shards = (int)native.size();
  std::string first_name = Basename(native[0].path);
  size_t pos = first_name.find("-00001-of-");
  if (pos == std::string::npos) Die("assemble: bad native split name");
  std::string suffix = first_name.substr(pos + 10);
  // Dense shard: hardlink native shard 1 unchanged.
  {
    std::string dst = out_dir + "/" + out_prefix + "-00001-of-" + suffix;
    std::error_code ec;
    if (fs::exists(dst)) {
      if (!force) Die("assemble: output exists (use --force): " + dst);
      fs::remove(dst);
    }
    fs::create_hard_link(native[0].path, dst, ec);
    if (ec) fs::copy_file(native[0].path, dst, fs::copy_options::overwrite_existing);
  }

  struct Task {
    int kind;  // 0 = copy range, 1 = quantize expert
    int src_fd, dst_fd;
    uint64_t src_off, dst_off, bytes;
    const Tensor* src_t;  // quantize source metadata
    const Tensor* out_t;
    uint32_t expert;
    const Shard* native_shard;
  };
  std::vector<Task> tasks;
  std::map<std::string, std::string> source_kind;
  uint64_t total_out = 0;
  for (size_t si = 1; si < native.size(); ++si) {
    if (!only.empty() && !only.count((uint32_t)(si + 1))) continue;
    const Shard& nsh = native[si];
    const std::string out_path = out_dir + "/" + out_prefix + "-" +
                                 [&]() {
                                   char b[32];
                                   std::snprintf(b, sizeof b, "%05llu",
                                                 (unsigned long long)(si + 1));
                                   return std::string(b);
                                 }() + "-of-" + suffix;
    if (fs::exists(out_path) && !force)
      Die("assemble: output exists (use --force): " + out_path);
    std::vector<Tensor> tensors = nsh.tensors;
    uint64_t cursor = 0;
    for (auto& t : tensors) {
      int layer = LayerOf(t.name), proj = ProjOf(t.name);
      if (layer < 0 || proj < 0) Die("assemble: bad tensor " + t.name);
      auto it = plan.find(layer);
      if (it == plan.end()) Die("assemble: plan missing layer");
      int nt = proj == 0 ? it->second.gate_up : it->second.down;
      t.type = (uint32_t)nt;
      const int64_t ne0 = (int64_t)t.dims[0];
      uint64_t rows = 1;
      for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
      uint64_t bytes = (uint64_t)ggml_row_size((ggml_type)t.type, ne0) * rows;
      cursor = AlignUp(cursor, kAlign);
      t.rel_off = cursor;
      t.bytes = bytes;
      cursor += bytes;
    }
    std::string part = out_path + ".part";
    FILE* f = std::fopen(part.c_str(), "wb+");
    if (!f) Die("assemble: cannot create " + part);
    uint64_t data_start = 0;
    if (!WriteShardHeader(f, nsh, tensors, "DeepSeek-V4.1-Flash-1214-Turbo",
                          (uint32_t)si, (uint32_t)n_shards, &data_start))
      Die("assemble: header failed");
    if (fallocate(fileno(f), 0, 0, (off_t)(data_start + cursor)) != 0) {
      if (ftruncate(fileno(f), (off_t)(data_start + cursor)) != 0)
        Die("assemble: preallocate failed");
    }
    std::fclose(f);
    int out_fd = open(part.c_str(), O_RDWR);
    int nsh_fd = open(nsh.path.c_str(), O_RDONLY);
    if (out_fd < 0 || nsh_fd < 0) Die("assemble: open failed");
    tasks.clear();
    tasks.shrink_to_fit();
    for (size_t i = 0; i < tensors.size(); ++i) {
      const Tensor& nt = tensors[i];
      const Tensor& st = nsh.tensors[i];
      const std::string& name = nt.name;
      const Tensor* mt = mixed_tensors.count(name) ? mixed_tensors[name] : nullptr;
      const Shard* ms = mixed_shard.count(name) ? mixed_shard[name] : nullptr;
      bool copy_mixed = nt.type != GGML_TYPE_MXFP4 && mt && mt->type == nt.type;
      bool copy_native = nt.type == GGML_TYPE_MXFP4;
      if (copy_mixed || copy_native) {
        const uint64_t src_off = copy_mixed
            ? ms->data_start + mt->rel_off
            : nsh.data_start + st.rel_off;
        const uint64_t src_bytes = copy_mixed ? TensorBytes(*mt) : TensorBytes(st);
        if (src_bytes != nt.bytes)
          Die("assemble: size mismatch copying " + name);
        const char* kind = copy_mixed ? "mixed-copy" : "native-copy";
        source_kind[name] = kind;
        Task tk{};
        tk.kind = 0;
        tk.src_fd = -1;  // resolved in worker from path
        tk.dst_fd = -1;
        tk.src_off = src_off;
        tk.dst_off = data_start + nt.rel_off;
        tk.bytes = nt.bytes;
        tk.out_t = &nt;
        tk.src_t = copy_mixed ? mt : &st;
        tk.native_shard = copy_mixed ? ms : &nsh;
        tasks.push_back(tk);
      } else {
        if (st.type != GGML_TYPE_MXFP4)
          Die("assemble: requant source not native MXFP4 for " + name);
        source_kind[name] = "brquant";
        const uint32_t ne = (uint32_t)st.dims[2];
        for (uint32_t e = 0; e < ne; ++e) {
          Task tk{};
          tk.kind = 1;
          tk.src_t = &st;
          tk.out_t = &nt;
          tk.native_shard = &nsh;
          tk.expert = e;
          tk.dst_off = data_start + nt.rel_off +
                       (uint64_t)e * (nt.bytes / ne);
          tasks.push_back(tk);
        }
      }
    }
    // Paths for fds: store in each task's source pointer lookup. We open per
    // worker per task? Use the shard paths already available via pointers.
    // Simpler: create per-worker fds lazily keyed by shard path map below.
    struct PathMap { std::mutex mu; std::map<std::string, int> fds; } pm;
    const std::string out_path_for_fd = part;
    std::atomic<size_t> next(0);
    auto get_fd = [&](const std::string& path) {
      // read-only open per call cached in thread_local map is overkill; open
      // once per task kind via a global map guarded by pm.mu.
      return 0;
    };
    (void)get_fd;
    // Reassign worker using a thread-local open of the task's shard path.
    auto worker = [&]() {
      std::vector<uint8_t> buf(8u << 20);
      std::vector<uint8_t> in, q;
      std::vector<float> f, im;
      std::map<const Shard*, int> open_shards;
      int outfd = open(out_path_for_fd.c_str(), O_RDWR);
      if (outfd < 0) Die("assemble: open output failed");
      while (true) {
        size_t idx = next.fetch_add(1);
        if (idx >= tasks.size()) break;
        const Task& tk = tasks[idx];
        if (tk.kind == 0) {
          int sfd = -1;
          auto it = open_shards.find(tk.native_shard);
          if (it == open_shards.end()) {
            sfd = open(tk.native_shard->path.c_str(), O_RDONLY);
            if (sfd < 0) Die("assemble: open source failed");
            open_shards[tk.native_shard] = sfd;
          } else sfd = it->second;
          uint64_t done = 0;
          while (done < tk.bytes) {
            size_t take = (size_t)std::min<uint64_t>(buf.size(), tk.bytes - done);
            PreadAll(sfd, buf.data(), take, tk.src_off + done);
            PwriteAll(outfd, buf.data(), take, tk.dst_off + done);
            done += take;
          }
        } else {
          const Tensor& st = *tk.src_t;
          const Tensor& ot = *tk.out_t;
          const uint64_t cols = st.dims[0], rows = st.dims[1], ne = st.dims[2];
          const uint64_t src_row = (uint64_t)ggml_row_size(GGML_TYPE_MXFP4, (int64_t)cols);
          const uint64_t src_per = src_row * rows;
          const uint64_t out_row = (uint64_t)ggml_row_size((ggml_type)ot.type, (int64_t)cols);
          const uint64_t out_per = out_row * rows;
          if (in.size() < src_per) in.resize(src_per);
          if (q.size() < out_per) q.resize(out_per);
          if (f.size() < cols * rows) f.resize(cols * rows);
          if (im.size() < cols) im.assign(cols, 1.0f);
          int sfd = -1;
          auto it = open_shards.find(tk.native_shard);
          if (it == open_shards.end()) {
            sfd = open(tk.native_shard->path.c_str(), O_RDONLY);
            if (sfd < 0) Die("assemble: open source failed");
            open_shards[tk.native_shard] = sfd;
          } else sfd = it->second;
          PreadAll(sfd, in.data(), src_per,
                   tk.native_shard->data_start + st.rel_off +
                       (uint64_t)tk.expert * src_per);
          const auto* impv = imx.Get(LayerOf(st.name), ProjOf(st.name) == 1 ? 1 : 0, cols);
          const float* imp = impv ? impv->data() : im.data();
          DecodeMxfp4(in.data(), f.data(), cols * rows);
          size_t wrote = ggml_quantize_chunk((ggml_type)ot.type, f.data(), q.data(),
                                             0, (int64_t)rows, (int64_t)cols,
                                             imp);
          if (wrote != out_per) Die("assemble: quantize size mismatch");
          PwriteAll(outfd, q.data(), out_per, tk.dst_off);
        }
      }
      close(outfd);
      for (auto& [p, fd] : open_shards) close(fd);
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    close(nsh_fd);
    close(out_fd);
    if (std::rename(part.c_str(), out_path.c_str()) != 0)
      Die("assemble: rename failed");
    total_out += data_start + cursor;
    std::printf("assemble: wrote %s (%.2f GB)\n", out_path.c_str(),
                (double)(data_start + cursor) / 1e9);
    std::fflush(stdout);
  }
  // Manifest with per-layer type and where each tensor came from.
  {
    std::ofstream m(out_dir + "/turbo-manifest.json");
    m << "{\n  \"schema\": \"deepriver-turbo-manifest-v1\",\n"
      << "  \"name\": \"DeepRiver-V4.1-Flash-Turbo (candidate)\",\n"
      << "  \"native\": \"" << native_dir << "\",\n"
      << "  \"mixed\": \"" << mixed_dir << "\",\n"
      << "  \"dense\": \"native MXFP8/BF16/F32 shard hardlinked unchanged\",\n"
      << "  \"layer_plan\": [\n";
    size_t k = 0;
    for (const auto& [layer, e] : plan) {
      m << "    {\"layer\": " << layer << ", \"gate_up\": \""
        << Types::Name(e.gate_up) << "\", \"down\": \"" << Types::Name(e.down)
        << "\"}" << (++k < plan.size() ? "," : "") << "\n";
    }
    m << "  ],\n  \"tensor_sources\": {\n";
    size_t n = 0;
    for (const auto& [name, src] : source_kind) {
      m << "    \"" << name << "\": \"" << src << "\""
        << (++n < source_kind.size() ? "," : "") << "\n";
    }
    m << "  }\n}\n";
  }
  std::printf("assemble: complete (%d layers), %.2f GB expert shards\n",
              (int)plan.size(), total_out / 1e9);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: brquant measure --source DIR --out JSON [...]\n"
                 "       brquant build   --source DIR --out DIR --plan PLAN.json [...]\n");
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "measure") return CmdMeasure(argc - 1, argv + 1);
  if (cmd == "build") return CmdBuild(argc - 1, argv + 1);
  if (cmd == "assemble") return CmdAssemble(argc - 1, argv + 1);
  Die("unknown command " + cmd);
}
