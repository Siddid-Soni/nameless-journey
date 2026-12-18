; The Nameless Journey - Windows tester installer (Inno Setup 6.3+).
;
; Built by .github/workflows/windows-installer.yml:
;   iscc /DAppVersion=0.3.0 /DStageDir=<staged bundle> /DOutDir=<dist> nameless-journey.iss
;
; Installs per user (no admin prompt) into %LOCALAPPDATA%\Programs\The Nameless Journey, then
; downloads the two dialogue models (SHA256-checked) from Hugging Face with a progress page.
; Re-running a newer installer keeps already-downloaded models, so updates take seconds.

#include "models.iss.inc"

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#ifndef StageDir
  #define StageDir "..\..\..\dist\stage"
#endif
#ifndef OutDir
  #define OutDir "..\..\..\dist"
#endif

#define AppName "The Nameless Journey"
#define AppExe "nameless-journey.exe"
#define RuntimeDir "{app}\game\assets\runtime"

[Setup]
AppId={{6F0B6B53-6C2E-4C1A-9C77-2B7E1D0A4E11}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=The Nameless Journey test build
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutDir}
OutputBaseFilename=NamelessJourney-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExe}
CloseApplications=force
; Models (~3.1 GB) are downloaded to the temp folder first, then moved into place.
ExtraDiskSpaceRequired=6800000000

[Messages]
ReadyLabel2a=Click Install to continue. The installer will also download the dialogue model (about 3.1 GB) - this takes a few minutes and only happens the first time.

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{localappdata}\NamelessJourney\logs"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "--backend openai"; WorkingDir: "{app}"
Name: "{group}\{#AppName} (simple mode, no GPU)"; Filename: "{app}\{#AppExe}"; Parameters: "--fast-mock"; WorkingDir: "{app}"
Name: "{group}\Open logs folder"; Filename: "{localappdata}\NamelessJourney\logs"
Name: "{group}\Tester guide"; Filename: "{app}\README-TESTERS.txt"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Parameters: "--backend openai"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Run]
Filename: "{app}\{#AppExe}"; Parameters: "--backend openai"; WorkingDir: "{app}"; Description: "Play {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{#RuntimeDir}\{#S2File}"
Type: files; Name: "{#RuntimeDir}\{#S2File}.sha256"
Type: files; Name: "{#RuntimeDir}\{#DraftFile}"
Type: files; Name: "{#RuntimeDir}\{#DraftFile}.sha256"

[Code]
var
  DownloadPage: TDownloadWizardPage;
  NeedS2, NeedDraft: Boolean;

function RuntimePath(Name: String): String;
begin
  Result := ExpandConstant('{#RuntimeDir}\') + Name;
end;

{ A model counts as installed when the file exists and its .sha256 marker (written after a
  verified download) matches the hash this installer expects. Avoids re-hashing 2.7 GB. }
function ModelInstalled(Name, Sha: String): Boolean;
var
  Marker: AnsiString;
begin
  Result := FileExists(RuntimePath(Name)) and LoadStringFromFile(RuntimePath(Name + '.sha256'), Marker)
            and (Lowercase(Trim(String(Marker))) = Lowercase(Sha));
end;

function OnDownloadProgress(const Url, FileName: String; const Progress, ProgressMax: Int64): Boolean;
begin
  Result := True;
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage('Downloading the dialogue model',
    'This happens once (about 3.1 GB). Keep this window open; you can use your PC meanwhile.',
    @OnDownloadProgress);
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID <> wpReady then
    Exit;
  NeedS2 := not ModelInstalled('{#S2File}', '{#S2Sha256}');
  NeedDraft := not ModelInstalled('{#DraftFile}', '{#DraftSha256}');
  if not (NeedS2 or NeedDraft) then
    Exit;
  DownloadPage.Clear;
  if NeedS2 then
    DownloadPage.Add('{#S2Url}', '{#S2File}', '{#S2Sha256}');
  if NeedDraft then
    DownloadPage.Add('{#DraftUrl}', '{#DraftFile}', '{#DraftSha256}');
  DownloadPage.Show;
  try
    repeat
      try
        DownloadPage.Download;
        Result := True;
      except
        if DownloadPage.AbortedByUser then
        begin
          Result := False;
          Break;
        end;
        Result := False;
        if SuppressibleMsgBox('The download did not finish:' + #13#10 + GetExceptionMessage + #13#10#13#10 +
             'Check your internet connection and click Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) <> IDRETRY then
          Break;
      end;
    until Result;
  finally
    DownloadPage.Hide;
  end;
end;

procedure PlaceModel(Name, Sha: String);
var
  Src, Dst: String;
begin
  Src := ExpandConstant('{tmp}\') + Name;
  Dst := RuntimePath(Name);
  ForceDirectories(ExtractFileDir(Dst));
  DeleteFile(Dst);
  DeleteFile(Dst + '.sha256');
  if not RenameFile(Src, Dst) then
    if not FileCopy(Src, Dst, False) then
      RaiseException('Could not copy ' + Name + ' into ' + ExtractFileDir(Dst));
  SaveStringToFile(Dst + '.sha256', Sha, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    if NeedS2 then
      PlaceModel('{#S2File}', '{#S2Sha256}');
    if NeedDraft then
      PlaceModel('{#DraftFile}', '{#DraftSha256}');
  end;
end;
