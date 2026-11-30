"use strict";

// Export exact small matrices and RDMs from the existing shared implementation.
const fs = require("node:fs");
const { _internals: core } = require("../../src/kikuchi.cjs");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const structure = core.structure(input.dimension, input.level);
let output;
if (input.action === "matrix") {
  output = core.denseOperator(core.op(structure, input.coefficients), structure.D);
} else if (input.action === "density") {
  output = core.density(input.vector, structure);
} else {
  throw new Error("Expected matrix or density action");
}
// The runner reads native little-endian IEEE-754 doubles; supported on this host.
process.stdout.write(Buffer.from(output.buffer, output.byteOffset, output.byteLength));
