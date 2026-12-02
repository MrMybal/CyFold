#include "core/Trace.h"

int main() {
    int calls = 0;
    CYFOLD_TRACE_SCOPE(nonexistentScopeName());
    CYFOLD_TRACE_THREAD_NAME(nonexistentThreadName());
    CYFOLD_TRACE_VALUE(nonexistentMetric, ++calls);
    CYFOLD_TRACE_LOG(nonexistentLevel, nonexistentCategory(), ++calls);
    CYFOLD_TRACE_GPU_ZONE(nonexistentName(), nonexistentQueue, nonexistentFrame, ++calls, nonexistentEnd);
    return calls;
}
