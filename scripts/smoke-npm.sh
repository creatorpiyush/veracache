#!/bin/sh
# Installs the npm package from its packed files in an empty folder, and runs its
# tests there. Finds files that are missing from what gets published, which tests
# in the source folder cannot. Build the package first, then:
#
#   sh scripts/smoke-npm.sh
set -eu
cd "$(dirname "$0")/../crates/veracache-node"
folder=$(mktemp -d)
trap 'rm -rf "$folder"' EXIT

# The binary is published as a package of its own, one for each platform.
cp package.json "$folder"
npx napi create-npm-dirs --cwd "$folder"
for binary in veracache.*.node; do
  platform=${binary#veracache.}
  platform=${platform%.node}
  cp "$binary" "$folder/npm/$platform/"
  npm pack --silent --pack-destination "$folder" "$folder/npm/$platform"
done
npm pack --silent --pack-destination "$folder"

ai=$(node -p 'require("./package.json").devDependencies.ai')
cp -R test "$folder/test"
cd "$folder"
rm package.json
npm init --yes > /dev/null
npm install --silent --no-audit --no-fund ./*.tgz "ai@$ai"
node --test --test-timeout=30000 test/*.test.mjs
