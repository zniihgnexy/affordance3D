# iPhone AR demo v0: drawer state memory (printed markers)

Issue AFFO-40, parent issue AFFO-7. The phone is an iPhone 14 (no LiDAR); the object is one drawer of a white metal
cabinet in the office.

**What it shows:**
- Visit 1: the app remembers three things:
  - how the drawer can move, that is its sliding axis and travel;
  - the state the drawer was in;
  - what the inside looked like.
- Visit 2: the app measures how far the drawer is open now and explains the change with the remembered axis, for
  example "Drawer: closed → opened 23 cm".
- Tap the drawer and its state history pops up; tap again and the inside seen last time is shown, semi-transparent,
  where the drawer is.

**How v0 does it:**
- The drawer is measured with two printed markers: A on the drawer front, B on the cabinet body.
- Everything is stored in B's frame, so seeing B means the cabinet is found again. No room map is needed and nothing
  depends on relocalising between visits.
- A corner of the screen always says "v0: drawer measured with printed markers".

## Preparation

Preparation is AFFO-39:
- Xcode signed in to an Apple ID (a free account is enough);
- the phone paired with the Mac, with Developer Mode on;
- both markers stuck on, printed from the two images in `ios/markers/`.

Before installing the app, run once from the root of the repository on the Mac:

```bash
bash ios/set_team.sh
```

The script reads the Team ID from the Apple Development certificate in the keychain (the OU field of the certificate's
subject) and writes it to `ios/Local.xcconfig`. Git ignores that file, so signing changes no tracked file.
- If the script says there is no certificate: open Xcode → Settings → Accounts, select your Apple ID, click Manage
  Certificates, add an Apple Development certificate with the + at the bottom left, and run the script again.
- You can also give the Team ID yourself: `bash ios/set_team.sh ABCDE12345`.

## Install, option 1: one command

From the root of the repository on the Mac:

```bash
bash ios/install_to_iphone.sh
```

The script, in order:
- finds Xcode;
- runs `set_team.sh` first if there is no `ios/Local.xcconfig`;
- finds the connected iPhone;
- builds and signs (`xcodebuild -allowProvisioningUpdates`);
- installs and launches (`xcrun devicectl`).

## Install, option 2: by hand from Xcode

1. In Terminal, at the root of the repository on the Mac, run `git pull --ff-only`. Then run `bash ios/set_team.sh`
   (only the first time).
2. Double-click `ios/DrawerMemory.xcodeproj` in Finder, or run `open ios/DrawerMemory.xcodeproj` in Terminal.
3. The run destination is at the top centre of the Xcode window: "DrawerMemory" on the left, a device name on the
   right. Click the device name and choose your iPhone (not a simulator: a simulator has no camera, so there is no
   AR). The phone must be connected by cable or have "Connect via network" ticked.
4. Product → Run, or ⌘R. The first build takes a minute or two.
5. After the first install the phone reports an untrusted developer. On the phone open Settings → General → VPN &
   Device Management, select your Apple ID and tap Trust. Then press ⌘R again in Xcode, or tap the app icon.

**Notes:**
- **Do not change the Team or the Bundle Identifier in Xcode's Signing & Capabilities.** A change there is written
  into `ios/DrawerMemory.xcodeproj` and makes the next `git pull` conflict.
  - To change the team, run `bash ios/set_team.sh <Team ID>`, then close and reopen the project.
  - If you already changed it, restore it with `git checkout -- ios/DrawerMemory.xcodeproj`.
- If Xcode offers "Update to recommended settings", click "Don't Update" or ignore it, for the same reason.
- With a free account the installed app stops opening after 7 days. Then press ⌘R again or rerun
  `bash ios/install_to_iphone.sh`. The memory on the phone is kept.

## The demo in three acts

Start about 0.5 m from the cabinet with both A and B in view; once both are found you can step back to about 1 m.
`A ✓ B ✓` at the top right means both markers are found; next to it is the frame rate.

The line at the bottom of the screen always says what to do next. There is one main button; its name changes with the
step.

**Act 1: Remember (visit 1)**
1. On the home screen tap "Visit 1: Remember".
2. Close the drawer, press "Record: closed" and hold steady for half a second.
3. Open the drawer and press "Record: open". The message shows the recorded travel and rotation. A rotation above
   about 3° gives "This does not look like a straight slide".
4. With the drawer open, point down into it from a little higher up and press "Photograph inside".
5. Close the drawer and press "Save".

To start again, press "Back" and choose "Visit 1: Remember" again.

**Act 2: someone moves the drawer**

Another person opens the drawer, takes something out and leaves the drawer open. The app is not used in this act.

**Act 3: Come back (visit 2)**
1. On the home screen tap "Visit 2: Come back" and point at the cabinet. Once the markers are found, an orange box, an
   arrow along the sliding direction and the label "Drawer: closed → opened 20 cm" appear.
2. **Tap the drawer:** the "Drawer history" card pops up, with the line "14:30 opened 20 cm — changed while away" (in
   orange).
3. **Push the drawer back:** the label and the card slide with the drawer and the number goes down live. After about
   1 s at rest the card gains a "closed" line.
4. **Tap the drawer again:** the see-through picture appears. It shows the inside photographed in act 1, so the item
   taken away is still in it, labelled "Inside (seen 09:02)". The see-through is drawn only while the drawer is
   closed; while it is open the bottom of the card says "See-through: on (shows when closed)".
5. **Tap the drawer again:** the card and the see-through are hidden.

Notes:
- Taps outside the drawer do nothing. A tap on the drawer gives a light haptic and a flash of the orange box.
- What visit 2 sees is shown for this visit only and is not written back to the memory, so "Come back" can be
  rehearsed any number of times and "changed while away" appears every time.

**Screen recording:** press "Hide" and the hint and the buttons disappear, while the card, the labels and the
see-through stay. Record with iOS's own screen recording. Afterwards tap the top-right corner of the screen (nothing is
drawn there) to bring the buttons back.

## Settings (gear)

- **Visit 1:**
  - Width and height of the drawer front, 40 × 12 cm by default, centred on marker A. This box is also the area to tap
    on visit 2.
  - "Tap two corners of the drawer front on screen": use this when marker A is not in the middle of the drawer front.
    Tap the top-left and then the bottom-right corner, and the box follows the taps.
  - The box is saved with the memory.
- **Visit 2:** "See-through position".
  - "Top" is the default: the picture is drawn where the inside really is, inside the cabinet;
  - "Front" puts it flat on the drawer front.

## Troubleshooting

- **`set_team.sh` finds no certificate although Xcode shows one,** or Keychain Access marks the certificate as not
  trusted: the Mac may lack Apple's current intermediate certificate. Download "Worldwide Developer Relations - G3"
  from https://www.apple.com/certificateauthority/ and double-click it to add it to the login keychain, then rerun the
  script.
- **Xcode says "Cycle in dependencies between targets":** Xcode's build cache is stale. Product → Clean Build Folder
  (⇧⌘K), then build again.
- **After the first install the app does not open (untrusted developer):** on the phone open Settings → General → VPN &
  Device Management, select your Apple ID and tap Trust.
- **After 7 days the app does not open:** apps signed with a free account are valid for 7 days. Install again; the
  memory file is kept.
- **The camera view is black:** open the phone's own Camera app. If it is black too, the problem is the phone, not the
  app: restart the phone and check that nothing covers the lens.
- **A marker is not found (`A –` or `B –` at the top right):**
  - get closer, 30 to 50 cm, and face the marker as squarely as you can; A is only 10 cm wide and is lost from far
    away or at a steep angle;
  - enough light; the markers flat and without glare;
  - print at "Actual size": marker A must measure 10.0 cm. A wrong size scales every measured distance.
- **The numbers are far from the tape measure:** check that the markers are flat, then redo act 1 holding the phone
  steady.
- **Tapping the drawer does nothing:** tap inside the orange box or within 5 cm of it. If the box is off, change its
  size in Settings or tap two corners again, then redo act 1.
- **To start from scratch:** "Clear memory" on the home screen deletes the memory and the pictures on the phone.

## Files

- `ios/DrawerMemoryCore/`: a pure Swift geometry package, without ARKit. It does:
  - the sliding axis from two states, the projected opening, whether anything changed, the label text;
  - the state history and the tap cycle;
  - the snapshot projection and the memory JSON.

  Its tests use synthetic poses: run `bash ios/test_core.sh` (with Xcode installed this is `swift test`).
- `ios/DrawerMemory/`: the app itself, SwiftUI with ARKit and RealityKit, portrait. It is a synced folder in the
  project, so Swift files added here need no project regeneration.
- `ios/DrawerMemory.xcodeproj` is generated from `ios/project.yml` with XcodeGen 2.46.0. Run `xcodegen generate` in
  `ios/` only after changing `project.yml`.
- `ios/set_team.sh` and `ios/install_to_iphone.sh`: signing and installing. Personal values are written only to the
  ignored `ios/Local.xcconfig`; the repository holds the template `ios/Local.xcconfig.example`.
- `ios/markers/`: the two markers and the script that makes them. The side of each reference image is the printed side:
  A is 0.10 m, B is 0.15 m.
- Files on the phone are in the app's Documents: `memory.json` (axis, closed pose, state, history events, snapshot
  pose), `snapshot.jpg`, `interior.png`. None of them goes into the repository, nor do photos or recordings of the
  office.
