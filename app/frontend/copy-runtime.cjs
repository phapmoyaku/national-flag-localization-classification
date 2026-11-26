const { copyFileSync, mkdirSync } = require("fs");
const { join, dirname } = require("path");
const vendor = join(__dirname, "../static/ui/vendor");
mkdirSync(vendor, { recursive: true });
for (const name of ["react", "react-dom"]) {
  const root = dirname(require.resolve(name + "/package.json"));
  const filename = name + ".production.min.js";
  copyFileSync(join(root, "umd", filename), join(vendor, filename));
  copyFileSync(join(root, "LICENSE"), join(vendor, name + ".LICENSE.txt"));
}
