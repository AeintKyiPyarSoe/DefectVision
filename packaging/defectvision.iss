; Inno Setup recipe for the installer: iscc /DVersion=1.0.0 packaging\defectvision.iss
#ifndef Version
  #error Pass the version with /DVersion=
#endif

[Setup]
AppId={{3E0B7C52-91D4-4F0A-8B6E-5C2A7D14F963}
AppName=DefectVision
AppVersion={#Version}
AppPublisher=Aeint Kyi Pyar Soe
AppPublisherURL=https://github.com/AeintKyiPyarSoe/DefectVision
DefaultDirName={autopf}\DefectVision
; Installs for the current user, so no administrator is needed
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
SetupIconFile=defectvision.ico
UninstallDisplayIcon={app}\DefectVision.exe
OutputDir=..\dist
OutputBaseFilename=DefectVision-{#Version}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"

[InstallDelete]
; An older version may hold files that this one no longer has
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\DefectVision\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\DefectVision"; Filename: "{app}\DefectVision.exe"
Name: "{autodesktop}\DefectVision"; Filename: "{app}\DefectVision.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DefectVision.exe"; Description: "Start DefectVision"; Flags: postinstall nowait skipifsilent
