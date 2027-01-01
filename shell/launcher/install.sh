#!/usr/bin/env bash
# Reinstall the Apsis one-click desktop shortcut and app-menu entry.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SHELL_DIR="$(cd "$HERE/.." && pwd)"
FORGE_DIR="$(cd "$SHELL_DIR/../forge" && pwd)"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
APP_DIR="$HOME/.local/share/applications"
mkdir -p "$HOME/.local/bin" "$ICON_DIR" "$APP_DIR" "$SHELL_DIR/bin"
cp -f "$HERE/apsis-app" "$HOME/.local/bin/apsis"
chmod +x "$HOME/.local/bin/apsis"
cp -f "$HERE/apsis-shell.svg" "$ICON_DIR/apsis-shell.svg"
cp -f "$HERE/apsis-forge.svg" "$ICON_DIR/apsis-forge.svg"
cat > "$APP_DIR/Apsis Shell.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Apsis Shell
Comment=Launch Apsis engine, daemon and GUI with one click
Comment[ru]=Запуск Apsis (движок + демон + интерфейс) одним ярлыком
Exec=$HOME/.local/bin/apsis start
Icon=$ICON_DIR/apsis-shell.svg
Terminal=false
Categories=Development;
StartupNotify=true
StartupWMClass=apsis-shell-gui
Actions=Restart;Stop;

[Desktop Action Restart]
Name=Перезапустить интерфейс и демон
Exec=$HOME/.local/bin/apsis restart

[Desktop Action Stop]
Name=Остановить интерфейс и демон
Exec=$HOME/.local/bin/apsis stop
EOF
chmod +x "$APP_DIR/Apsis Shell.desktop"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
[ -n "$DESKTOP_DIR" ] || DESKTOP_DIR="$HOME/Desktop"
mkdir -p "$DESKTOP_DIR"
cp -f "$APP_DIR/Apsis Shell.desktop" "$DESKTOP_DIR/Apsis Shell.desktop"
chmod +x "$DESKTOP_DIR/Apsis Shell.desktop"
gio set "$DESKTOP_DIR/Apsis Shell.desktop" metadata::trusted true 2>/dev/null || true
if [ -x "$FORGE_DIR/build/apsis-forge" ]; then
  cat > "$APP_DIR/Apsis Forge.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Apsis Forge
Comment=Launch Apsis Forge
Comment[ru]=Запуск Apsis Forge
Exec=$FORGE_DIR/build/apsis-forge
Icon=$ICON_DIR/apsis-forge.svg
Terminal=false
Categories=Development;
StartupNotify=true
EOF
  chmod +x "$APP_DIR/Apsis Forge.desktop"
  cp -f "$APP_DIR/Apsis Forge.desktop" "$DESKTOP_DIR/Apsis Forge.desktop"
  chmod +x "$DESKTOP_DIR/Apsis Forge.desktop"
  gio set "$DESKTOP_DIR/Apsis Forge.desktop" metadata::trusted true 2>/dev/null || true
fi
echo "Installed: $DESKTOP_DIR/Apsis Shell.desktop"
echo "CLI: $HOME/.local/bin/apsis {start|restart|stop|stop-all|status|logs|forge}"
