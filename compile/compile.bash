unzip -o ~/Downloads/cross_platform_build.zip -d .
sed -i '' 's/-o mlp_backend/-o mlp_framework/' compile.bash
git add -A
git commit -m "Rename module to mlp_framework and add cross-platform build"
git push
git tag v1.0.0
git push origin v1.0.0