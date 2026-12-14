/* DeepRiver layout check: runs the engine's shard discovery on real files
 * without loading the engine, HIP or any tensor data. Prints the plan as
 * text; exits non-zero when the layout is unsupported or inconsistent. */
#include <cstdio>
#include <string>
#include <vector>

#include "runtime/shard_layout.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s SHARD-00001-of-N.gguf [...]\n", argv[0]);
    return 2;
  }
  std::vector<std::string> shards(argv + 1, argv + argc);
  for (const std::string& path : shards) {
    deepriver::ShardHeader header;
    std::string error;
    if (!deepriver::ScanShard(path, &header, &error)) {
      std::fprintf(stderr, "error: %s\n", error.c_str());
      return 1;
    }
    std::printf("shard %s: v%u, %llu tensors, %llu metadata entries, "
                "split=%s%u/%u, tensors=%s%llu, engram=%s\n",
                path.c_str(), header.version,
                (unsigned long long)header.n_tensors,
                (unsigned long long)header.n_kv,
                header.has_split ? "" : "none ",
                header.has_split ? header.split_no + 1 : 0,
                header.has_split ? header.split_count : 0,
                header.has_split_tensors ? "" : "none ",
                (unsigned long long)header.split_tensors,
                header.has_engram_table ? "yes" : "no");
  }
  deepriver::LayoutPlan plan;
  std::string error;
  if (!deepriver::DiscoverLayout(shards, &plan, &error)) {
    std::fprintf(stderr, "error: %s\n", error.c_str());
    return 1;
  }
  std::printf("layout: %u shards, Engram table shard %u of %u%s\n",
              plan.shard_count, plan.engram_index + 1, plan.shard_count,
              plan.engram_is_last ? " (last)" : "");
  std::printf("engram: %s\n", plan.engram.c_str());
  for (const std::string& path : plan.backbone)
    std::printf("backbone: %s\n", path.c_str());
  return 0;
}
