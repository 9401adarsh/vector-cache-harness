#pragma once

#include "vector_cache_harness/artifact_io.hpp"

// Frozen H1 replay with total-memory or diagnostic payload-only budgets.
// Counts modeled search work; measures policy access only, not search or storage latency.
json replay(const fs::path& config_path, const fs::path& index_path,
            const fs::path& trace_path);
