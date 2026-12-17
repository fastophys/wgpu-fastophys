// Builds the WASM module of oasis's AR(2) deconvolution, the Rust crate oasis/, into vendor/oasis.wasm, which
// src/demix/oasis_worker.js loads. It needs cargo with the target wasm32-unknown-unknown and wasm-ld: on Debian the
// packages rustc, cargo, libstd-rust-dev-wasm32 and lld. Run it after a change of oasis/:
//
//     npm run oasis
import { execFileSync } from "node:child_process";
import { copyFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const crate = fileURLToPath(new URL("./oasis/", import.meta.url));
execFileSync("cargo", ["build", "--release", "--target", "wasm32-unknown-unknown"], { cwd: crate, stdio: "inherit" });
copyFileSync(
    new URL("./oasis/target/wasm32-unknown-unknown/release/oasis.wasm", import.meta.url),
    new URL("./vendor/oasis.wasm", import.meta.url)
);
