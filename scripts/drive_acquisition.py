"""Google Drive destination for the PDF acquisition command."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import re
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser


SCOPE = "https://www.googleapis.com/auth/drive.file"
NEW_FOLDER_NAME = "AI Scholar PDFs"
FOLDER_MIME = "application/vnd.google-apps.folder"
FILE_FIELDS = "id,name,parents,trashed,mimeType,size,sha256Checksum,appProperties"


def folder_reference(link):
    url = urlsplit(link)
    match = re.fullmatch(r"/drive/(?:u/\d+/)?folders/([\w-]+)/?", url.path, re.ASCII)
    if url.scheme != "https" or url.netloc != "drive.google.com" or not match:
        raise ValueError("Use an HTTPS Google Drive folder link")
    key = parse_qs(url.query).get("resourcekey", [None])[0]
    if key and not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError("Invalid Drive resource key")
    return match[1], key


def desktop_credentials(client, folder):
    from google_auth_oauthlib.flow import Flow

    flow = Flow.from_client_secrets_file(str(client), [SCOPE], autogenerate_code_verifier=True)
    callback = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *unused):
            pass

        def do_GET(self):
            params = parse_qs(urlsplit(self.path).query)
            if params.get("state") != [state]:
                self.send_error(400, "Unexpected OAuth callback")
                return
            callback.update(params)
            body = b"Authorization received. Return to PowerShell."
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        flow.redirect_uri = f"http://127.0.0.1:{server.server_port}/"
        options = dict(access_type="offline", prompt="consent select_account",
                       include_granted_scopes="false")
        if folder is not None:
            options.update(prompt="consent", trigger_onepick="true",
                           allow_folder_selection="true", file_ids=folder)
        url, state = flow.authorization_url(**options)
        action = ("Select the requested folder in Google Picker." if folder is not None
                  else "Sign in to the Google account where the new folder should be created.")
        print(f"{action} If the browser does not open, use:")
        print(url, flush=True)
        webbrowser.open(url)
        server.timeout = 1
        deadline = time.monotonic() + 300
        while not callback and time.monotonic() < deadline:
            server.handle_request()

    if not callback.get("code"):
        raise RuntimeError("Google sign-in was declined or did not complete.")
    if folder is not None and callback.get("picked_file_ids") != [folder]:
        raise RuntimeError("Authorization requires selecting the exact Drive folder in Picker")
    if set(callback.get("scope", [""])[0].split()) != {SCOPE}:
        raise RuntimeError("Google did not return exactly the requested drive.file scope")
    flow.fetch_token(code=callback["code"][0], timeout=30)
    return flow.credentials


def folder_access_problem(parent, folder, *, validate_upload=False):
    if parent.get("id") != folder:
        return "Drive returned a missing or different folder ID."
    if parent.get("mimeType") != FOLDER_MIME:
        return f"Drive returned a non-folder item (MIME type {parent.get('mimeType')!r})."
    if parent.get("trashed") is True:
        return "Drive reports that the folder is in the trash."
    capability = (parent.get("capabilities") or {}).get("canAddChildren")
    if capability is False:
        if validate_upload and parent.get("isAppAuthorized") is True:
            return None
        return "Drive returned canAddChildren=false for the OAuth account."
    if capability is not True:
        return "Drive response did not include a true canAddChildren capability."
    return None


def write_json(path, value):
    staging = path.with_suffix(".tmp")
    with staging.open("w", encoding="utf-8") as target:
        target.write(value)
        target.flush()
        os.fsync(target.fileno())
    staging.replace(path)


class DriveDestination:
    def __init__(self, client, state, folder, resource_key, *, check_only=False, validate_upload=False):
        from google.auth.exceptions import RefreshError
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
        from googleapiclient.errors import HttpError

        self.folder = folder
        self.resource_key = resource_key
        self.http_error = HttpError
        self.validated_upload = False
        token = state / "token.json"
        client_id = json.loads(client.read_text(encoding="utf-8-sig"))["installed"]["client_id"]
        credentials = None
        if token.exists():
            saved = json.loads(token.read_text(encoding="utf-8"))
            if set(saved.get("scopes") or []) != {SCOPE} or saved.get("client_id") != client_id:
                raise RuntimeError("Saved token must match the desktop client and use only drive.file")
            credentials = Credentials.from_authorized_user_info(saved, [SCOPE])
            try:
                if not credentials.valid:
                    credentials.refresh(Request())
            except RefreshError:
                credentials = None
        if credentials is None:
            credentials = desktop_credentials(client, folder)
        service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        self.files = service.files()
        if folder is None:
            account = self.execute(service.about().get(fields="user(permissionId)"))
            owner = account.get("user", {}).get("permissionId")
            if not owner:
                raise RuntimeError("Drive did not identify the signed-in account.")
            folder = self.my_drive_folder(state / "folder.json", client_id, owner)
            self.folder = folder
        if check_only:
            user = self.execute(service.about().get(fields="user(emailAddress)")).get("user", {})
            print("OAuth account (compare privately with the account in Drive): "
                  + (user.get("emailAddress") or "email address unavailable"), flush=True)
        try:
            parent = self.execute(self.files.get(
                fileId=folder, supportsAllDrives=True,
                fields="id,mimeType,trashed,isAppAuthorized,capabilities(canAddChildren)"))
        except HttpError as error:
            if error.resp.status in (403, 404):
                raise RuntimeError(f"Drive folder metadata request returned HTTP {error.resp.status}. "
                                   "Check that the OAuth account and Picker grant match the folder.") from None
            raise
        if check_only:
            print(f"Folder authorized for this app: {parent.get('isAppAuthorized')!r}")
        problem = folder_access_problem(parent, folder, validate_upload=validate_upload)
        if problem:
            raise RuntimeError(problem if check_only else f"{problem} Rerun with --check-drive.")
        if check_only:
            print("Drive confirms the exact folder has canAddChildren=true.")
            return
        if validate_upload:
            print("Validating Drive write access with one new, verified PDF.", flush=True)
        write_json(token, credentials.to_json())
        self.remote = {}

    def my_drive_folder(self, path, client_id, owner):
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("client_id") != client_id or saved.get("owner") != owner:
                raise RuntimeError("New-folder state belongs to a different OAuth client or Google account.")
        else:
            file_id = self.execute(self.files.generateIds(count=1, space="drive"))["ids"][0]
            saved = dict(client_id=client_id, owner=owner, folder=file_id, confirmed=False)
            write_json(path, json.dumps(saved))

        file_id = saved["folder"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
            raise RuntimeError("New-folder state contains an invalid Drive folder ID.")

        if not saved["confirmed"]:
            # Omitting parents creates the item in My Drive root. Reuse the reserved ID on retry.
            try:
                self.execute(self.files.create(
                    body={"id": file_id, "name": NEW_FOLDER_NAME, "mimeType": FOLDER_MIME,
                          "appProperties": {"aiScholarRootFolder": file_id}},
                    fields="id"))
            except self.http_error as error:
                if error.resp.status != 409:
                    raise

        query = ("'root' in parents and trashed = false and "
                 f"appProperties has {{ key='aiScholarRootFolder' and value='{file_id}' }}")
        response = self.execute(self.files.list(q=query, spaces="drive",
                                               fields="nextPageToken,incompleteSearch,files(id,mimeType)",
                                               pageSize=100))
        if not any(item.get("id") == file_id and item.get("mimeType") == FOLDER_MIME
                   for item in response.get("files", [])):
            raise RuntimeError("Could not verify the saved AI Scholar folder in My Drive root. "
                               "Rerun with the same state directory to retry verification.")
        if not saved["confirmed"]:
            saved["confirmed"] = True
            write_json(path, json.dumps(saved))
        return file_id

    def execute(self, request):
        if self.resource_key:
            request.headers["X-Goog-Drive-Resource-Keys"] = f"{self.folder}/{self.resource_key}"
        return request.execute(num_retries=3)

    def attach(self, db):
        self.db = db
        db.execute("""CREATE TABLE IF NOT EXISTS drive_pending (
            paper_id TEXT PRIMARY KEY,
            result TEXT NOT NULL
        )""")
        page = None
        while True:
            response = self.execute(self.files.list(
                q=f"'{self.folder}' in parents and trashed = false",
                fields=f"nextPageToken,incompleteSearch,files({FILE_FIELDS})",
                pageSize=1000, pageToken=page, supportsAllDrives=True,
                includeItemsFromAllDrives=True))
            if response.get("incompleteSearch"):
                raise RuntimeError("Drive returned an incomplete folder listing")
            for item in response.get("files", []):
                paper_id = item.get("appProperties", {}).get("aiScholarPaperId")
                if paper_id:
                    if paper_id in self.remote:
                        raise RuntimeError(f"Multiple Drive files already exist for {paper_id}")
                    self.remote[paper_id] = item
            page = response.get("nextPageToken")
            if not page:
                break

    def verify(self, item, result):
        if (item.get("trashed") or self.folder not in item.get("parents", [])
                or item.get("mimeType") != "application/pdf"
                or item.get("appProperties", {}).get("aiScholarPaperId") != result["paper_id"]
                or item.get("sha256Checksum") != result["sha256"]
                or item.get("size") != str(result["size"])):
            raise RuntimeError(f"Drive file failed verification for {result['paper_id']}")
        result.update(outcome="uploaded", drive_file_id=item["id"],
                      drive_file_url=f"https://drive.google.com/file/d/{item['id']}/view",
                      relative_path=item["name"])
        self.remote[result["paper_id"]] = item
        return result

    def pending(self, paper_id):
        row = self.db.execute("SELECT result FROM drive_pending WHERE paper_id = ?",
                              (paper_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def find_pending(self, result):
        try:
            return self.execute(self.files.get(fileId=result["drive_file_id"],
                                               fields=FILE_FIELDS, supportsAllDrives=True))
        except self.http_error as error:
            if error.resp.status != 404:
                raise
            return None

    def resume(self, paper_id, result):
        if result and result["outcome"] == "uploaded":
            item = self.remote.get(paper_id)
            if item:
                return self.verify(item, result)
            # A previous upload may have been moved or trashed. Stop rather than recreate it.
            raise RuntimeError(f"Previously uploaded Drive file is missing for {paper_id}")
        pending = self.pending(paper_id)
        if pending:
            item = self.remote.get(paper_id) or self.find_pending(pending)
            if item:
                return self.verify(item, pending)
            return None
        return result

    def upload(self, result, filename, media):
        from googleapiclient.http import MediaIoBaseUpload

        paper_id = result["paper_id"]
        previous = self.remote.get(paper_id)
        if previous:
            return self.verify(previous, result)
        pending = self.pending(paper_id)
        file_id = (pending["drive_file_id"] if pending else self.execute(
            self.files.generateIds(count=1, space="drive"))["ids"][0])
        result.update(drive_file_id=file_id, relative_path=None)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO drive_pending VALUES (?, ?)",
                            (paper_id, json.dumps(result)))
        request = self.files.create(
            body={"id": file_id, "name": filename, "parents": [self.folder],
                  "appProperties": {"aiScholarPaperId": paper_id}},
            media_body=MediaIoBaseUpload(media, mimetype="application/pdf",
                                         chunksize=8 * 1024 ** 2, resumable=True),
            fields=FILE_FIELDS, supportsAllDrives=True)
        try:
            item = self.execute(request)
        except self.http_error as error:
            if error.resp.status in (403, 404):
                raise RuntimeError(
                    f"Drive rejected the PDF upload (HTTP {error.resp.status}): "
                    f"{error._get_reason()}"
                ) from None
            if error.resp.status != 409:
                raise
            item = self.find_pending(result)
            if item is None:
                raise
        verified = self.verify(item, result)
        self.validated_upload = True
        return verified
