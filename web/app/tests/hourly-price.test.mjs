import assert from "node:assert/strict"
import { test } from "node:test"

import { usdAnHour } from "../src/panels/format.ts"

test("a price an hour is told as it is, never less, as the CLI tells it (cl-1737)", () => {
  for (const [micros, told] of [[1_441_000, "$1.441"], [1_440_000, "$1.44"], [3_403_001, "$3.404"], [400, "$0.001"], [90_000_000, "$90.00"], [0, "$0.00"]]) {
    assert.equal(usdAnHour(micros), told)
  }
})
