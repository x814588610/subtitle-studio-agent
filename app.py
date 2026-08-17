from subtitle_studio.log import setup_logging
from subtitle_studio.ui import SubtitleStudioApp

if __name__ == "__main__":
    setup_logging()
    SubtitleStudioApp().run()