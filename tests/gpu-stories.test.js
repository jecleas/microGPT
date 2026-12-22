import { checkGpu } from "./gpu-checks.js";

checkGpu("stories260k", 200);
// Also checks tables that are too big for one binding, here 1 MB, and so are done in parts.
checkGpu("stories15m", 200, { bindingLimit: 1 << 20 });
