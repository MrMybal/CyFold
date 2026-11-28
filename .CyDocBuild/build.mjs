import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const workspace = dirname(fileURLToPath(import.meta.url));
const root = process.env.CYDOC_ROOT
  ? resolve(process.env.CYDOC_ROOT)
  : resolve(workspace, 'node_modules/cydoc');
const command = process.argv[2] ?? 'build';
if (!['build', 'check'].includes(command)) {
  throw new Error('Usage: node build.mjs build|check');
}
if (Number(process.versions.node.split('.')[0]) < 22) {
  throw new Error('Documentation generation requires Node.js 22 or later.');
}
let pkg;
try {
  pkg = JSON.parse(await readFile(resolve(root, 'package.json'), 'utf8'));
} catch {
  throw new Error('Set CYDOC_ROOT to a built CyDoc 0.2.0 checkout or install its local package. See .CyDocBuild/README.md.');
}
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error(`Expected cydoc 0.2.0; received ${pkg.name} ${pkg.version}.`);
}
const result = spawnSync(process.execPath, [
  resolve(root, 'tools/cli.mjs'),
  command, resolve(workspace, 'cydoc.config.json')
], { cwd: workspace, stdio: 'inherit' });
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;
if (process.exitCode === 0) {
  const data = resolve(workspace, '../Documentation/DocData');
  await copyFile(resolve(root, 'LICENSE'), resolve(data, 'CyDoc.LICENSE.txt'));
  const notices = [];
  for (const [name, license] of [
    ['marked', 'LICENSE.md'], ['prismjs', 'LICENSE'], ['esbuild', 'LICENSE.md']
  ]) {
    let packageRoot = resolve(root, 'node_modules', name);
    try { await readFile(resolve(packageRoot, 'package.json')); }
    catch { packageRoot = resolve(root, '..', name); }
    const dependency = JSON.parse(await readFile(resolve(packageRoot, 'package.json'), 'utf8'));
    notices.push(`${name} ${dependency.version}\n${await readFile(resolve(packageRoot, license), 'utf8')}`);
  }
  await writeFile(resolve(data, 'THIRD_PARTY_NOTICES.txt'), notices.join('\n\n'), 'utf8');
}
