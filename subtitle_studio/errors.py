class SubtitleStudioError(RuntimeError):
    """业务错误基类：message 可直接展示给用户，不暴露堆栈。"""