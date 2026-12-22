import { checkFloat32 } from "./engine-checks.js";

// The first 40 positions of each text: float32 is slow at this size.
checkFloat32("qwen2.5-0.5b", 40);
