"""告警通知：把需要人处理的消息发到外部命令（可选，默认不发）。

配置：config.yaml 的 ``memory.memoriae.alert_cmd`` 写一条命令模板。
命令最后一个参数写 ``{text}`` 时替换为消息正文，否则正文追加到命令末尾。
路径建议用正斜杠（shlex 按 POSIX 规则解析）。

示例::

    memory:
      memoriae:
        alert_cmd: "curl -s -X POST https://example.com/alert -d {text}"

未配置时只记一条 warning 日志，不影响主流程。
"""
import logging
import shlex
import subprocess

logger = logging.getLogger(__name__)


def send_alert(text: str, cmd_template: str = "", timeout: int = 90) -> None:
    """按配置把告警发到外部命令。任何失败都只记日志，不抛异常。"""
    text = text or ""
    template = (cmd_template or "").strip()
    if not template:
        logger.warning("未配置 alert_cmd，告警仅写入日志：%s",
                       text.replace("\n", " ")[:500])
        return
    try:
        parts = shlex.split(template)
    except ValueError:
        logger.error("alert_cmd 解析失败：%r", template)
        return
    if not parts:
        return
    if parts[-1] == "{text}":
        args = parts[:-1] + [text]
    else:
        args = parts + [text]
    try:
        p = subprocess.run(
            args, capture_output=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
        if p.returncode != 0:
            logger.error("告警发送失败 rc=%s err=%s",
                         p.returncode, (p.stderr or "")[:300])
        else:
            logger.info("告警已发送（%d 字）", len(text))
    except Exception:
        logger.exception("告警发送异常（不影响主流程）")
