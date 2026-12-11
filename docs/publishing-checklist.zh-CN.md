# GitHub 发布清单

建议仓库名：`noisy-label-learning`

Description: Group-aware noisy-label detection and robust classification with
forward correction, filtered LDA, and weighted logistic regression.

Topics: `machine-learning`, `noisy-labels`, `scikit-learn`, `classification`,
`label-noise`, `reproducible-research`, `python`.

1. 征得同组成员同意，确认课程规定允许公开代码及聚合实验结果；确认署名。
2. 在 GitHub 新建同名 **Private** 仓库，不预先初始化 README、.gitignore 或许可证。
3. 解压此 ZIP，终端进入 `noisy-label-learning` 文件夹。
4. 检查文件内容，确保没有加入原始课设数据、报告、逐行结果或学号。合成数据和运行结果已默认忽略。
5. 在确认无误后执行（将 YOUR_USERNAME 替换为自己的 GitHub 用户名）：

```sh
git init
git add .
git status --short
# 确认暂存文件没有课程数据或个人信息后再继续
git commit -m "feat: initialize noisy label learning project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/noisy-label-learning.git
git push -u origin main
```

6. 在 GitHub Actions 页面查看 CI，首次运行成功后再设置分支保护（按账户可用功能）。
7. 添加 Description 与 Topics；确认署名、学校与团队授权及合适的许可证后再考虑公开。
8. 初次发布可用 `v0.1.0`，不要上传课设提交压缩包或个人身份文件。
9. 后续通过 Issues 记录 bug / 功能；在 feature 分支修改并提交 PR；每次发布更新 CHANGELOG。

若首次 push 未认证，可使用 GitHub Desktop 登录并发布此本地仓库（先选择私有）。
