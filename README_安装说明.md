# PhoenaTranslator 干净重装包

版本：`2026.12.11b-checkpoint-font-merge`

这是当前已修正翻译程序的恢复安装版。它只包含运行所需的程序与依赖文件以及安装元数据（测试保留在源码仓库，不进安装包），不包含任何旧任务、PDF/EPUB、翻译结果、缓存、日志、虚拟环境或密钥。

## 相对上一版的变化

本版加一项：通过Telegram发消息，一是模型Key切换提醒，二是每个文件翻译结束的通知。上一版是`2026.11.19-llm-key-failover`。

- 在`/etc/phoena-translator/translator.env`同时设`TRANSLATOR_TELEGRAM_BOT_TOKEN`和`TRANSLATOR_TELEGRAM_CHAT_ID`才发消息，缺一项就不发。消息为纯文本，在后台发送，超时10秒，不重试。发不出去只在日志记一条WARNING，不影响翻译，也不改任务状态。日志里不含token。
- Key切换提醒（`TRANSLATOR_TELEGRAM_KEY_ALERTS`，默认开，只在双Key模式下起作用）：主力不可用并改用备用、切回主力、两把Key都不可用，每次状态变化发一条，不随请求数重复。同一种提醒至少相隔`TRANSLATOR_TELEGRAM_MIN_INTERVAL_SECONDS`（默认1800秒），间隔内压下的次数写进下一条同类提醒；间隔内被压下的状态，间隔一到由下一个请求补发。
- 完成通知（`TRANSLATOR_TELEGRAM_NOTIFY_DONE`，默认关，设`1`开启）：每个文件翻译结束发一条。成功的写页数、保留原文的页和用时，失败的先写能分辨的类别（两把Key都不可用、所有页退回原文、文件无法解析、任务被中断、程序内部错误），再接任务记录里的错误，最多300字。每个任务只发一次，服务重启不会为已结束的任务重发。
- `TRANSLATOR_TELEGRAM_LABEL`设消息开头的【标签】（默认`PhoenaTranslator`），`TRANSLATOR_TELEGRAM_DISABLE=1`关闭全部消息。变量全表见`README.md`的“Telegram 通知”一节。
- 安装器在原有三问之后多问一项可选的Telegram设置，直接回车即跳过。重装时，旧`translator.env`里的`LLM_*`（主力、备用Key）、`OPENAI_*`、`CLAUDE_*`、`ANTHROPIC_*`、`TRANSLATOR_LLM_PROVIDER`与`TRANSLATOR_TELEGRAM_*`行原样保留，双Key与Telegram设置不必重填（上一版重装时双Key变量要重新填入）。
- 不设Telegram变量时行为与上一版完全相同。没有新增运行时依赖（发送只用Python标准库），提示词与页面缓存格式未改，上一版未完成的任务可直接续跑。

## 支持范围

- 已在当前生产基线确认：Debian 13、x86_64、Python 3.13。
- 安装器允许：Debian 12/13、Ubuntu 24.04；若系统尚无 Python，正式安装会先从 apt 引导安装 Python 3，再要求版本不低于 3.11。
- Debian 12 和 Ubuntu 24.04 是依据包元数据与安装守卫支持，未在本次环境中进行完整虚拟机启动测试。
- Ubuntu 22.04 的默认 Python 3.10 不支持当前锁定的 NumPy 版本。
- 目标主机需要 root 权限，以及访问 apt、PyPI 和翻译 LLM API 的网络。

## 安装

先在下载目录校验压缩包（校验文件与压缩包应在同一目录）：

```bash
sha256sum -c PhoenaTranslator-20261211b-checkpoint-font-merge-reinstall.tar.gz.sha256
tar -xzf PhoenaTranslator-20261211b-checkpoint-font-merge-reinstall.tar.gz
cd PhoenaTranslator-20261211b-checkpoint-font-merge-reinstall
# 可选的完整预检（需要系统已装 python3）
./install.sh --verify-only
sudo ./install.sh
```

安装器会依次询问：

1. 翻译 LLM 的 API Key（隐藏输入）；
2. OpenAI 兼容 API 的 Base URL；
3. 模型名（直接回车采用 `deepseek-v4-flash`）；
4. 可选的 Telegram 通知：先问 `Telegram bot token for notifications (Enter to skip)`（隐藏输入，直接回车或输入结束即跳过，不写任何 Telegram 配置）；填了 token 再问 `Telegram chat id`（数字，群组以 `-` 开头，或 `@频道名`）和 `Telegram: send a message when each file finishes? (yes/no) [no]`（每个文件翻译结束是否发一条，默认否）。`translator.env` 里已有 token 和 chat id 时只问最后一项，回车保持原设置。

Telegram token 输入时不回显，chat id 输入时照常显示，两者都不写进安装日志。变量含义见 `README.md` 的“Telegram 通知”一节。

安装过程不会调用翻译 LLM，因此安装本身不产生 LLM API 费用。API Key 不会出现在命令行参数、终端回显、普通日志或安装包中。正常完成后的持久副本位于 `/etc/phoena-translator/translator.env`，权限为 root:root、`0600`；安装事务期间的临时副本只存在于 root-only 回滚目录。

完成后在浏览器访问：

```text
http://服务器IP/
```

通用 nginx 配置只提供 HTTP 和 `/api/` 反向代理，不配置域名、DNS 或 TLS。应用进程只监听 `127.0.0.1:8501`。网站没有管理员令牌或登录限制，能访问该地址的人都能使用；如暴露到公网，请自行配置防火墙、TLS 或外部访问控制。

## 安装后的路径

```text
/opt/phoena-translator/releases/       版本化程序、网页与虚拟环境
/opt/phoena-translator/current         原子切换的当前版本符号链接
/etc/phoena-translator/translator.env  API 与运行配置（0600）
/var/lib/phoena-translator              root:phoena-translator、0750 的受保护数据根
/var/lib/phoena-translator/uploads      新建空上传目录
/var/lib/phoena-translator/outputs      新建空输出目录
/var/lib/phoena-translator/progress     新建空进度目录
/var/log/phoena-translator              日志目录
/var/lib/phoena-translator-installer    root-only 安装锁、事务状态与回滚副本
```

安装器不会导入或清空既有任务数据目录。数据根目录本身永久由 root 控制，服务账户只能写入 `uploads`、`outputs`、`progress` 和日志目录；重复安装会先停稳旧服务并确认没有遗留的服务账户进程、锁定父目录，再以 `O_NOFOLLOW` 打开每个子目录并通过文件描述符修复权限，从而避免 root 权限操作跟随服务账户可替换的路径。重复运行时，它会保留上述数据目录，把新版本完整构建在独立目录，通过一个原子 `current` 符号链接切换，并保留上一版本目录供人工恢复。nginx 的静态根目录只包含 `index.html`，不会公开 Python 源码。

安装器直接锁定已验证为 root:root、`0700` 的状态目录，使用 `flock` 防止并发运行，并在 `/var/lib/phoena-translator-installer/transaction.state` 写入不含密钥的持久事务状态。systemd 服务与该事务状态联锁：只要事务未提交，即使机器重启也不能自行启动。切换后先在不连接 nginx 的备用 loopback 端口运行降权、禁用旧任务恢复且不加载 API Key 的单进程探针；探针随安装器意外死亡而由内核终止。探针和静态网页检查通过、事务状态被持久清除后，生产服务才会启动，应用本身通过 loopback 健康检查后才启动 nginx 对外提供 API。SIGINT、普通失败、SIGKILL 或断电后，再次运行同一安装器会先执行幂等恢复，再开始新安装。事务中的 API 配置临时文件和旧配置备份位于 root-only 回滚目录，正常成功后删除；恢复时会先清除事务状态，再尽力清理回滚副本，因此不会出现“状态尚在、恢复副本已删”的提交窗口。若恰在提交后的极短清理窗口断电，下一次运行会清理遗留目录。若文件或配置恢复无法完成，安装器会保留状态、不继续覆盖，并尝试且核验服务停止；若文件已经安全恢复而仅服务重新激活失败，则事务状态保持已提交、两项服务保持停止、root-only 回滚副本保留，并明确报错。

## 常用检查

```bash
systemctl status phoena-translator --no-pager
systemctl status nginx --no-pager
curl -fsS http://127.0.0.1/api/health
journalctl -u phoena-translator -n 100 --no-pager
```

若要更换 API Key、地址或模型，可重新运行 `sudo ./install.sh`。安装器会重新验包并重建虚拟环境，不会删除任务数据。重新运行时，旧 `translator.env` 里的 `LLM_*`（主力、备用 Key）、`OPENAI_*`、`CLAUDE_*`、`ANTHROPIC_*`、`TRANSLATOR_LLM_PROVIDER` 与 `TRANSLATOR_TELEGRAM_*` 行原样保留，其余行按问答重写；要换 Telegram token 或 chat id，直接改 `translator.env` 后重启服务。

## 设计限制

- 依赖通过网络从 apt/PyPI 安装；本包没有携带体积很大的离线 wheelhouse。
- Python 依赖锁定版本，但没有内置 wheel 哈希或发布者签名；内部清单与外部压缩包 SHA-256 用于完整性校验，不构成独立发布者身份认证。
- `constraints.txt` 是 Python 3.13 上解析出的完整依赖闭包；其他允许系统仍会由 pip 进行兼容性判定。
- 程序由 gunicorn/systemd 启动；源码中的 `python app.py` 直接启动路径不是本发行版支持的服务入口。
- 若安装在完整验包前需要为最小化系统引导 Python，或在切换程序前失败，apt 已安装的软件包、专用系统账户和新建的空数据目录会保留；它们不含 API Key 或旧任务数据。程序、环境文件、systemd 与 nginx 的切换受持久事务恢复保护。
- 第三方依赖仍受各自许可证约束。

## 完整性

- `SOURCE_ALLOWLIST.txt`：`payload/` 下每个程序与依赖清单文件的相对路径。
- `MANIFEST.sha256`：安装目录中除该清单自身外的每个文件哈希。
- `verify_release.py`：确定性检查清单闭包、文件类型、排除项、源码语法和常见密钥形态。
- `SOURCE_IDENTITY.json`：记录生产发布路径、文件数、总字节数和有效载荷清单摘要。
- `HOST_RESTORE_CHECKLIST.md`：列出重装前需另行保存、重装后需恢复的主机级配置。
- 压缩包旁的 `.sha256`：校验整个下载文件。
