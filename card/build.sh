#!/bin/sh
# Renders butterflies_card.html to groovy_butterflies_card.png (2352x1320) with headless Chrome.
cd "$(dirname "$0")"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu \
  --screenshot="$PWD/groovy_butterflies_card.png" --window-size=1176,660 --force-device-scale-factor=2 \
  --hide-scrollbars "file://$PWD/butterflies_card.html" 2>/dev/null
echo "wrote $PWD/groovy_butterflies_card.png"
