#!/usr/bin/env python3
"""Exercise both range binders with one mounted synthetic video on Linux."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from collections.abc import Callable
from typing import NotRequired, TypedDict, cast
from urllib.parse import quote, urlencode
import uuid

from private_execution import contains, observed_run


class Measured(TypedDict):
    width: int
    height: int
    frames: int
    duration_ms: int


# The controller's answers, the fields this reads.
class Held(TypedDict):
    digest: str
    length: int


class Named(TypedDict):
    name: str
    sha256: NotRequired[str]


class AssetRow(TypedDict, total=False):
    duration_ms: int
    failure: object
    making: list[int]


class ProjectFile(TypedDict):
    path: str
    sha256: str
    absent: NotRequired[bool]


class LandedVersion(TypedDict):
    number: int
    runs: list[int]
    files: dict[str, ProjectFile]


class LandedAnswer(TypedDict):
    asset: AssetRow
    versions: list[LandedVersion]


class Version(TypedDict):
    number: int
    runs: list[int]


class AssetAnswer(TypedDict):
    asset: AssetRow
    versions: list[Version]


class RunInput(TypedDict):
    video: str


class RunRequest(TypedDict):
    input: RunInput


class Output(TypedDict):
    name: str
    status: str
    sha256: NotRequired[str]
    url: NotRequired[str]


class RunDetail(TypedDict, total=False):
    project_id: str
    machine: str
    status: str
    request: RunRequest
    output: list[Output]


class ToolRow(TypedDict):
    id: str
    local: NotRequired[bool]
    ui: NotRequired[str]


class Tools(TypedDict):
    tools: list[ToolRow]


class Queued(TypedDict):
    id: str
    added: int


# A still shown as it's saved, its run going on after: its file lands before the run ends.
LANDED_FIRST = '''# /// script
# requires-python = ">=3.12"
# dependencies = ["cozy-runtime[media]>=0.43.1", "msgspec>=0.19"]
# ///
import os
import time

import msgspec
from cozy_runtime.author import App, ImageFrame, Outputs
from cozy_runtime.media import ImageFile

app = App()


class Box(msgspec.Struct, kw_only=True):
    seconds: float = 6.0


class Still(msgspec.Struct):
    image: ImageFile


@app.tool(label="A still shown first")
def first(payload: Box, out: Outputs) -> Still:
    image = ImageFile.from_image(ImageFrame(16, 16, os.urandom(3) * 256), format="png")
    out.publish("image", image)
    time.sleep(payload.seconds)
    return Still(image)
'''


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def clips(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {path.name: digest(path) for path in directory.iterdir() if path.is_file()}


def video(path: Path) -> Measured:
    reply = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
         '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,duration',
         '-of', 'json', str(path)], capture_output=True,
    )
    assert reply.returncode == 0, 'ffprobe could not read the fixture video'
    stream, = json.loads(reply.stdout)['streams']
    assert stream['r_frame_rate'] == '24/1', 'the video is not 24 frames per second'
    return {'width': stream['width'], 'height': stream['height'],
            'frames': int(stream['nb_read_frames']),
            'duration_ms': round(float(stream['duration']) * 1000)}


def wait_for[T](read: Callable[[], T], ready: Callable[[T], bool], failure: str, within: float = 300) -> T:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        value = read()
        if ready(value):
            return value
        time.sleep(0.25)
    raise AssertionError(failure)


def exercise(args: argparse.Namespace, home: Path, receipt: dict[str, object]) -> None:
    project = args.project.resolve(strict=True)
    view = args.view.resolve(strict=True)

    def cli(*argv: str) -> bytes:
        reply = subprocess.run([str(args.cli), '--json', *argv], cwd=project, capture_output=True)
        receipt['last_cli_exit'] = reply.returncode
        assert reply.returncode == 0, 'the installed CLI refused the range fixture command'
        return reply.stdout

    receipt['stage'] = 'mount'
    status = json.loads(cli('vault', 'status'))
    assert status['encrypted'] and status['state'] == 'unlocked', 'the range fixture needs an unlocked vault'
    assert Path(status['view']).samefile(view), 'the fixture view is not the current mounted project'
    project_id = json.loads(cli('--full', 'status'))['project']['id']
    route = '/v1/projects/' + quote(project_id, safe='')
    holder_path = next(
        (p for p in ([Path(os.environ['XDG_RUNTIME_DIR']) / 'cozy/calcifer.lock.holder'] if os.environ.get('XDG_RUNTIME_DIR') else []) + [home / 'run/calcifer.lock.holder', home / 'calcifer/calcifer.lock.holder'] if p.exists()),
        home / 'run/calcifer.lock.holder',
    )
    holder = json.loads(holder_path.read_text(encoding='utf-8'))
    host, port = holder['address'].rsplit(':', 1)
    assert host in ('127.0.0.1', '[::1]'), 'the fixture needs the default loopback controller'

    def api(method: str, path: str, body: dict[str, object] | bytes | None = None,
            headers: dict[str, str] | None = None, expected: int | None = None) -> object:
        fields = {'Authorization': 'Bearer ' + holder['token'], **(headers or {})}
        if isinstance(body, dict):
            body = json.dumps(body).encode('utf-8')
            fields['Content-Type'] = 'application/json'
        if method == 'POST':
            fields['Idempotency-Key'] = uuid.uuid4().hex
        connection = HTTPConnection(host.strip('[]'), int(port), timeout=30)
        try:
            connection.request(method, path, body=body, headers=fields)
            reply = connection.getresponse()
            receipt['last_http_status'] = reply.status
            accepted = reply.status == expected if expected is not None else 200 <= reply.status < 300
            assert accepted, 'the controller answered with an unexpected status for the range fixture'
            return json.loads(reply.read())
        finally:
            connection.close()

    receipt['stage'] = 'scoped_import'
    source = view / 'files/movie.mp4'
    source_meta = video(source)
    assert source_meta == {'width': 320, 'height': 180, 'frames': 48, 'duration_ms': 2000}, 'the source is not the fixture two-second video'
    data = source.read_bytes()
    source_hash = 'sha256:' + hashlib.sha256(data).hexdigest()
    receipt['source'] = {'sha256': source_hash, **source_meta}
    upload = '/v1/project-files/' + quote(source_hash, safe='') + '?' + urlencode({'project': project_id})
    held = cast(Held, api('PUT', upload, data, {'Content-Type': 'application/octet-stream',
                                   'Content-Range': f'bytes 0-{len(data) - 1}/{len(data)}'}))  # cast: the upload's JSON
    assert held['digest'] == source_hash and held['length'] == len(data), 'the scoped upload did not hold the source bytes'
    imported = cast(Named, api('POST', route + '/imports', {'source': source_hash, 'name': 'vault_range_source', 'exact': True}))  # cast: the import's JSON
    assert imported['name'] == 'vault_range_source' and imported['sha256'] == source_hash, 'the scoped upload did not become the source asset'
    wait_for(lambda: cast(AssetAnswer, api('GET', route + '/assets/vault_range_source'))['asset'],  # cast: the asset's JSON
             lambda asset: asset.get('duration_ms') == source_meta['duration_ms'],
             'the source asset never became measured')

    receipt['stage'] = 'prepare_ranges'
    script = view / 'need.py'
    fixture = Path(__file__).parent / 'project'
    source = (fixture / 'tool.py').read_text(encoding='utf-8')
    marker = f'XS160_TOOL_DISCOVERY_{uuid.uuid4().hex}'
    with script.open('x', encoding='utf-8') as target:
        target.write(source + f'\n# {marker}\n')
    tool = str(script) + '/need'
    private_cache = view / '.vault-calcifer/clips'
    global_cache = home / 'cache/clips'
    before_global = clips(global_cache)
    receipt['global_before'] = len(before_global)

    def check_clip(label: str, before_private: dict[str, str], number: int) -> tuple[dict[str, str], str]:
        current_global = clips(global_cache)
        current_private = clips(private_cache)
        added = current_private.keys() - before_private.keys()
        # cast: widened, as the clip's text fields join it below
        cell = receipt[label] = cast(dict[str, object], {'run': number, 'private_added': len(added),
                                 'global_after': len(current_global),
                                 'global_unchanged': current_global == before_global})
        assert cell['global_unchanged'], 'the binding changed the global clip cache'
        assert len(added) == 1, 'the binding did not create exactly one new private clip'
        name, = added
        clip = (private_cache / name).resolve(strict=True)
        assert clip.is_relative_to(view), 'the clip resolved outside the mounted vault'
        clip_hash = 'sha256:' + current_private[name]
        cell.update(clip_sha256=clip_hash, clip_name_sha256=hashlib.sha256(name.encode()).hexdigest(),
                    clip_bytes=clip.stat().st_size, **video(clip))
        # cast: video()'s duration_ms, just merged in
        assert cell['frames'] == 24 and 900 <= cast(int, cell['duration_ms']) <= 1100, 'the cached clip is not the selected one-second range'
        assert (cell['width'], cell['height']) == (320, 180) and clip_hash != source_hash, 'the cached range is not a cut of the source'
        run = cast(RunDetail, api('GET', f'{route}/runs/{number}?detail=full'))  # cast: the run's JSON
        cell.update(project_id_matches=run.get('project_id') == project_id,
                    local_machine=run.get('machine') == 'local', run_status=run.get('status'))
        assert cell['project_id_matches'], 'the run did not retain the canonical project identity'
        assert cell['local_machine'], 'the run did not use the local machine'
        assert cell['run_status'] == 'completed', 'the actual project run did not complete'
        assert run['request']['input']['video'] == clip_hash, 'the run did not bind the new private clip digest'
        output, = [item for item in run['output'] if item['name'] == 'video']
        assert output['status'] == 'completed' and output.get('sha256'), 'the local function did not land its video'
        cell['output_sha256'] = output['sha256']
        return current_private, name

    receipt['stage'] = 'canvas_range'
    before_private = clips(private_cache)
    asset = 'vault_range_render'
    made = cast(Named, api('POST', route + '/assets', {'tool': tool, 'name': asset, 'kind': 'video', 'exact': True,
                                         'fields': {'video': '<vault_range_source:0-24>'}}))  # cast: the new asset's JSON
    assert made['name'] == asset, 'the render fixture asset was not created'
    receipt['stage'] = 'cold_private_tool_discovery'
    # A list answers at once with the tools it knows (cl-1168, #3747, on this RC by #3770): this code, never read, is read past the first
    # list, its landing told as `tools.changed`, and a list after that has it, as the page asks again. Within 30 s, as the one list
    # before it was (its request's timeout): the bar doesn't widen.
    began, lists = time.monotonic(), [0]

    def listed() -> list[ToolRow]:
        lists[0] += 1
        return cast(Tools, api('GET', '/v1/tools?' + urlencode({'project': project_id})))['tools']  # cast: the tool list's JSON

    wait_for(listed, lambda tools: any(row['id'] == tool and row.get('local') for row in tools),
             'cold discovery did not list the private tool within 30 s', within=30)
    took_ms = round((time.monotonic() - began) * 1000)
    receipt['private_tool_listed'] = {'lists': lists[0], 'ms': took_ms}
    print(f'cold discovery: the private tool listed in {took_ms} ms, on list {lists[0]}', flush=True)
    copies = view / '.vault-calcifer/code'
    shared_code = home / 'calcifer/code'
    markers = [marker.encode()]
    assert any(contains(path, markers) for path in copies.rglob('*.py')), 'private discovery did not stage the tool in its vault'
    assert not any(contains(path, markers) for path in shared_code.rglob('*.py')), 'private discovery copied source into the shared code cache'
    receipt['private_tool_discovery'] = {'staged_in_vault': True, 'shared_code_unchanged': True}
    receipt['stage'] = 'canvas_range'
    asked = cast(Queued, api('POST', route + '/runs', {'names': [asset], 'on': ['local']}))  # cast: the queued render's JSON
    assert asked['id'] == project_id and asked['added'] == 1, 'the canvas did not queue one render'

    def render_state() -> AssetAnswer:
        state = cast(AssetAnswer, api('GET', route + '/assets/' + asset))  # cast: the asset's JSON
        failure = state['asset'].get('failure')
        assert not failure, f'the canvas range render failed: {json.dumps(failure)[:1500]}'
        return state

    landed = wait_for(render_state, lambda state: bool(state['versions']), 'the canvas range render never landed')
    version, = landed['versions']
    number, = version['runs']
    before_cli, canvas_name = check_clip('canvas', before_private, number)
    cast(dict[str, object], receipt['canvas'])['version'] = version['number']  # cast: check_clip's cell

    receipt['stage'] = 'standalone_range'
    call = observed_run(cli('run', tool, 'video=<vault_range_source:24-48>', '--on', 'local'))
    after_cli, cli_name = check_clip('standalone', before_cli, call['number'])
    assert cli_name != canvas_name and after_cli.get(canvas_name) == before_cli[canvas_name], 'the second binding did not retain a distinct private clip'

    # A take whose file landed before its run ended is kept by its hash in the vault, as one that lands after: never "saved no file".
    receipt['stage'] = 'landed_first'
    script = view / 'first.py'
    with script.open('x', encoding='utf-8') as target:
        target.write(LANDED_FIRST)
    first = 'vault_landed_first'
    made = cast(Named, api('POST', route + '/assets', {'tool': str(script) + '/first', 'name': first, 'kind': 'image', 'exact': True, 'fields': {}}))  # cast: the new asset's JSON
    assert made['name'] == first, 'the landed-first asset was not created'
    asked = cast(Queued, api('POST', route + '/runs', {'names': [first], 'on': ['local']}))  # cast: the queued render's JSON
    assert asked['added'] == 1, 'the canvas did not queue the landed-first render'

    def first_state() -> LandedAnswer:
        state = cast(LandedAnswer, api('GET', route + '/assets/' + first))  # cast: the asset's JSON
        failure = state['asset'].get('failure')
        assert not failure, f'the landed-first render failed: {json.dumps(failure)[:1500]}'
        return state

    number, = wait_for(lambda: first_state()['asset'].get('making', []), bool, 'the landed-first render never ran')

    def first_run() -> RunDetail:
        return cast(RunDetail, api('GET', f'{route}/runs/{number}?detail=full'))  # cast: the run's JSON

    def here(run: RunDetail) -> bool:
        return any(item['name'] == 'image' and item.get('url') for item in run.get('output', []))

    seen = wait_for(first_run, lambda run: here(run) or run.get('status') in ('completed', 'failed', 'canceled'), 'the landed-first run never ended')
    cell: dict[str, object] = {'run': number, 'status_as_it_landed': seen.get('status')}
    receipt['landed_first'] = cell
    assert here(seen) and seen.get('status') == 'in_progress', 'its still did not land while its run went on'
    landed_first = wait_for(first_state, lambda state: bool(state['versions']), 'the landed-first take never landed')
    taken, = landed_first['versions']
    image = taken['files']['image']
    output, = [item for item in first_run()['output'] if item['name'] == 'image']
    kept = view / image['path']
    cell.update(version=taken['number'], absent=image.get('absent', False), kept=kept.is_file())
    assert image['sha256'] == output.get('sha256') and not image.get('absent'), 'the take does not hold the file its run landed'
    assert kept.is_file() and 'sha256:' + digest(kept) == image['sha256'], "the take's file is not in the vault"
    receipt['passed'] = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--view', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--cli', required=True, type=Path)
    args = parser.parse_args()
    runner = os.environ.get('RUNNER_TEMP')
    home = Path.home() / '.cozy'
    if (sys.platform != 'linux' or os.environ.get('GITHUB_ACTIONS') != 'true' or not runner
            or 'COZY_HOME' in os.environ or not args.out.resolve().is_relative_to(Path(runner).resolve())
            or args.cli.resolve() != (home / 'bin/cozy').resolve()):
        raise SystemExit('range custody requires the installed CLI on a fresh Linux CI runner')
    receipt: dict[str, object] = {'passed': False}
    try:
        exercise(args, home, receipt)
    except Exception as error:
        reason = str(error) if isinstance(error, AssertionError) else type(error).__name__
        receipt['failure'] = reason
        raise SystemExit(f'private range custody failed at {receipt.get("stage", "setup")}: {reason}') from None
    finally:
        args.out.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
