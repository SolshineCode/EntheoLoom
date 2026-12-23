; The EntheoLoom setup program (Inno Setup 6). build.py calls it with AppVersion and Program (the folder to install).
; Per user, no administrator rights. The person's files are in {localappdata}\EntheoLoom, never in the program folder:
; an update replaces the program folder, and the uninstaller asks before it touches anything else.

#define Data "{localappdata}\EntheoLoom"
; where Windows Settings > Display > Graphics keeps its choice for each program, for this user only
#define GpuKey "Software\Microsoft\DirectX\UserGpuPreferences"
#define GpuFast "GpuPreference=2;"

[Setup]
AppId={{9E0B6B0C-3C1D-4C52-9C0E-6E3B7C5F2A41}
AppName=EntheoLoom
AppVersion={#AppVersion}
AppVerName=EntheoLoom {#AppVersion}
AppPublisher=EntheoLoom contributors
AppPublisherURL=https://github.com/SolshineCode/EntheoLoom
AppSupportURL=https://github.com/SolshineCode/EntheoLoom/issues
AppCopyright=AGPL-3.0-or-later
VersionInfoVersion={#AppVersion}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\EntheoLoom
DisableDirPage=yes
DisableProgramGroupPage=yes
DefaultGroupName=EntheoLoom
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputBaseFilename=EntheoLoom-Setup-{#AppVersion}
SetupIconFile={#Program}\entheoloom.ico
UninstallDisplayIcon={app}\entheoloom.ico
UninstallDisplayName=EntheoLoom
Compression=lzma2/ultra64
LZMADictionarySize=262144
LZMAUseSeparateProcess=yes
SolidCompression=yes
WizardStyle=modern
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This puts [name/ver] on your computer, only for your own Windows account.%n%nYour loops, shows and settings are kept in a folder of their own. Installing a newer version later leaves them as they are.
FinishedLabel=EntheoLoom is ready. You find it in the Start menu.%n%nThe first time, it shows you three short steps in your browser: choose the screen, get the free loops, play a show.

[Tasks]
Name: "desktopicon"; Description: "Put an EntheoLoom icon on the desktop"
Name: "fastgraphics"; Description: "On a laptop with two graphics chips, use the faster one for EntheoLoom (uses more battery)"

[InstallDelete]
; an update must not leave old program files between the new ones
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\licences"

[Dirs]
Name: "{#Data}"; Flags: uninsneveruninstall

[Files]
Source: "{#Program}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Registry]
; only for this program's own python.exe, and never over a choice the person made in Windows Settings; the uninstaller takes it away
Root: HKCU; Subkey: "{#GpuKey}"; ValueType: string; ValueName: "{app}\python\python.exe"; ValueData: "{#GpuFast}"; Flags: createvalueifdoesntexist uninsdeletevalue; Tasks: fastgraphics

[Icons]
Name: "{group}\EntheoLoom"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m entheoloom.launcher"; WorkingDir: "{app}\app"; IconFilename: "{app}\entheoloom.ico"; Comment: "Live visuals that follow the music"
Name: "{group}\Close EntheoLoom"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m entheoloom.launcher --stop"; WorkingDir: "{app}\app"; IconFilename: "{app}\entheoloom.ico"; Comment: "Saves the show and closes EntheoLoom"
Name: "{group}\EntheoLoom files"; Filename: "{#Data}"; Comment: "Your loops, shows, recordings and settings"
Name: "{group}\Check this computer for EntheoLoom"; Filename: "{cmd}"; Parameters: "/k """"{app}\entheoloom.cmd"" doctor"""; WorkingDir: "{app}"; Comment: "Says whether this computer has what EntheoLoom needs"
Name: "{group}\Uninstall EntheoLoom"; Filename: "{uninstallexe}"
Name: "{autodesktop}\EntheoLoom"; Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m entheoloom.launcher"; WorkingDir: "{app}\app"; IconFilename: "{app}\entheoloom.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-I -m entheoloom.launcher"; WorkingDir: "{app}\app"; Description: "Open EntheoLoom now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\ffmpeg"
Type: filesandordirs; Name: "{app}\licences"

[Code]
function Command(const What: String): Integer;
var
  Code: Integer;
  Exe: String;
begin
  Result := -1;
  Exe := ExpandConstant('{app}\python\python.exe');
  if FileExists(Exe) then
    if Exec(Exe, '-I -m entheoloom ' + What, ExpandConstant('{app}\app'), SW_HIDE, ewWaitUntilTerminated, Code) then
      Result := Code;
end;

{ True when nothing of EntheoLoom runs any more. A running show is closed the polite way, which saves it. }
function CloseRunning(): Boolean;
begin
  Result := True;
  if Command('status') <> 0 then
    exit;
  if SuppressibleMsgBox('EntheoLoom is open. It has to close first; your show is saved.' + #13#10#13#10 + 'Close it now?',
                        mbConfirmation, MB_YESNO, IDYES) <> IDYES then
    Result := False
  else
    Result := Command('stop') = 0;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not CloseRunning() then
    Result := 'EntheoLoom is still open. Close it (Start menu, Close EntheoLoom) and run this setup again.';
end;

function InitializeUninstall(): Boolean;
begin
  Result := CloseRunning();
  if (not Result) and (not UninstallSilent()) then
    MsgBox('EntheoLoom is still open. Close it (Start menu, Close EntheoLoom) and uninstall again.', mbInformation, MB_OK);
end;

{ Unticked in an update: the choice an earlier setup made is taken back. One the person made in Windows Settings stays. }
procedure CurStepChanged(CurStep: TSetupStep);
var
  Value, Exe: String;
begin
  Exe := ExpandConstant('{app}\python\python.exe');
  if (CurStep = ssPostInstall) and not WizardIsTaskSelected('fastgraphics') then
    if RegQueryStringValue(HKEY_CURRENT_USER, '{#GpuKey}', Exe, Value) and (Value = '{#GpuFast}') then
      RegDeleteValue(HKEY_CURRENT_USER, '{#GpuKey}', Exe);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  Data := ExpandConstant('{#Data}');
  if (CurUninstallStep <> usPostUninstall) or UninstallSilent() or not DirExists(Data) then
    exit;
  if MsgBox('Do you also want to delete your own loops, shows, recordings and settings?' + #13#10#13#10 + Data + #13#10#13#10 +
            'No keeps them. They are there again if you install EntheoLoom later.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
    if not DelTree(Data, True, True, True) then
      MsgBox('Some files could not be deleted. They are in ' + Data, mbInformation, MB_OK);
end;
