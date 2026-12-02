"""Encode one HiSpace question for a multimodal HTTP protocol."""
from common import FPS, FRAMES_LEAD, TEXT_LEAD, VIDEO_LEAD, file_base64, fps2_count, jpeg_base64, prompt_text, sample_frames


def input_mode(value):
    return 'native-video' if value == 'video' else value


def _text(text, protocol):
    if protocol == 'genai':
        return {'text': text}
    return {'type': 'input_text' if protocol == 'responses' else 'text', 'text': text}


def _image(jpeg, protocol):
    if protocol == 'genai':
        return {'inlineData': {'mimeType': 'image/jpeg', 'data': jpeg}}
    url = 'data:image/jpeg;base64,' + jpeg
    if protocol == 'responses':
        return {'type': 'input_image', 'image_url': url, 'detail': 'auto'}
    return {'type': 'image_url', 'image_url': {'url': url}}


def question_parts(question, closing, mode, protocol):
    """Build the ordered user content, with the same sampled JPEGs and timestamps across providers."""
    mode = input_mode(mode)
    if mode == 'timestamped-frames':
        frames = sample_frames(question['video'], fps2_count(question))
        parts = []
        for time_sec, frame in frames:
            parts.append(_text(f't = {time_sec:.1f} s', protocol))
            parts.append(_image(jpeg_base64(frame), protocol))
        lead = FRAMES_LEAD.format(len(frames))
    elif mode == 'native-video':
        if protocol == 'responses':
            raise ValueError('Responses accepts timestamped-frames or text; native-video is unsupported')
        video = file_base64(question['video'])
        if protocol == 'genai':
            parts = [{'inlineData': {'mimeType': 'video/mp4', 'data': video}, 'videoMetadata': {'fps': FPS}}]
        else:
            parts = [{'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,' + video}}]
        lead = VIDEO_LEAD
    elif mode == 'text':
        parts = []
        lead = TEXT_LEAD
    else:
        raise ValueError(f'unknown input mode {mode!r}')
    parts.append(_text(prompt_text(question, lead, closing), protocol))
    return parts
