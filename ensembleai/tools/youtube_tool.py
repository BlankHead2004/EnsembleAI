from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
from .tools import Tool, ToolResult
from .transcript import assemble_transcript

# Roughly how much transcript to hand the model. The whole thing is used when
# it fits; long videos are truncated rather than sliced out of the middle.
MAX_TRANSCRIPT_CHARS = 12000


class YouTubeTranscriptTool(Tool):
    def __init__(self, api_key, keyword, channel_name=None, max_chars=MAX_TRANSCRIPT_CHARS):
        self.api_key = api_key
        self.channel_name = channel_name
        self.keyword = keyword
        self.max_chars = max_chars

    def _fail(self, message):
        return ToolResult(message, error=message)

    def use(self, agent, context=""):
        try:
            return self._lookup()
        except Exception as exc:
            return self._fail(f"YouTube request failed: {exc}")

    def _lookup(self):
        youtube = build("youtube", "v3", developerKey=self.api_key)

        if self.channel_name:
            channel_response = youtube.search().list(
                q=self.channel_name,
                part="snippet",
                type="channel",
                maxResults=1,
            ).execute()

            if not channel_response.get("items"):
                return self._fail("Channel not found!")

            channel_id = channel_response["items"][0].get("id", {}).get("channelId")
            if not channel_id:
                return self._fail("Channel not found!")

            search_response = youtube.search().list(
                channelId=channel_id,
                q=self.keyword,
                part="snippet",
                type="video",
                maxResults=1,
                order="relevance",
            ).execute()
        else:
            search_response = youtube.search().list(
                q=self.keyword,
                part="snippet",
                type="video",
                maxResults=1,
                order="viewCount",
            ).execute()

        if not search_response.get("items"):
            return self._fail("No videos found for the keyword!")

        video = search_response["items"][0]
        video_id = video.get("id", {}).get("videoId") if isinstance(video.get("id"), dict) else None
        if not video_id:
            return self._fail("No video id was returned for the keyword.")
        title = video.get("snippet", {}).get("title", "")

        try:
            transcript = YouTubeTranscriptApi().fetch(video_id).to_raw_data()
        except TranscriptsDisabled:
            return self._fail("Transcript is disabled for this video.")
        except NoTranscriptFound:
            return self._fail("No transcript found for this video.")
        except VideoUnavailable:
            return self._fail("This video is unavailable.")

        text = assemble_transcript(title, video_id, transcript, self.max_chars)
        if not text:
            return self._fail("The transcript for this video is empty.")
        return text
