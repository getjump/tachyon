//! Screen control of the Mac for a coding agent, the counterpart of the
//! phone's accessibility service: the windows on the screen are read through
//! the Accessibility API as numbered elements, and actions refer to them by
//! number. What has no text there (a picture, a video, a game) is seen in a
//! screenshot by the cloud model chosen to look ([`look`]). Hand-written FFI
//! to ApplicationServices, CoreGraphics and CoreFoundation, so no crate is
//! needed.

#[cfg(target_os = "macos")]
use mac as imp;
#[cfg(not(target_os = "macos"))]
use other as imp;

#[cfg(target_os = "macos")]
pub use imp::launched_by_app;
pub use imp::{click, key, open_app, read, scroll, shot, type_text};

/// The error the screen tools give while Settings, Screen control is off.
pub const SCREEN_CONTROL_OFF: &str =
    "Screen control is off. Turn it on in Tachyon's Settings, Screen control, and try again.";

/// The two privacy permissions screen control needs, as the Preferences page
/// shows them. macOS grants them to the app that runs the code: Tachyon, or
/// for `mac-mcp` started from a terminal or by another agent, that parent.
#[derive(serde::Serialize)]
pub struct Access {
    /// Screen control exists on this OS.
    supported: bool,
    /// Accessibility: reading and operating other apps' windows.
    accessibility: bool,
    /// Screen Recording: the screenshot a cloud model looks at.
    screen_recording: bool,
}

fn access() -> Access {
    let (accessibility, screen_recording) = imp::access();
    Access {
        supported: cfg!(target_os = "macos"),
        accessibility,
        screen_recording,
    }
}

#[tauri::command]
pub async fn screen_access() -> Access {
    access()
}

/// Asks macOS for `which` (`accessibility` or `screen_recording`): its
/// permission dialog the first time, and always the matching System Settings
/// pane, since a refused request shows no dialog again.
#[tauri::command]
pub async fn screen_access_request(which: String) -> Result<Access, String> {
    imp::request(&which)?;
    Ok(access())
}

/// The screen, or its front window (`part` "window"), as the chosen cloud
/// model sees it ([`crate::look`]).
pub async fn look(
    cloud: &crate::cloud::Cloud,
    question: &str,
    part: &str,
) -> Result<String, String> {
    let model = crate::look::eyes(cloud)?;
    let part = part.to_string();
    let shot = tokio::task::spawn_blocking(move || shot(&part))
        .await
        .map_err(|e| e.to_string())??;
    crate::look::ask(cloud, &model, shot, question).await
}

#[cfg(not(target_os = "macos"))]
mod other {
    const NOT_MAC: &str = "Screen control works only on macOS.";

    pub fn access() -> (bool, bool) {
        (false, false)
    }
    pub fn request(_which: &str) -> Result<(), String> {
        Err(NOT_MAC.into())
    }
    pub fn read() -> Result<String, String> {
        Err(NOT_MAC.into())
    }
    pub fn click(_element: usize) -> Result<String, String> {
        Err(NOT_MAC.into())
    }
    pub fn type_text(_element: Option<usize>, _text: &str, _enter: bool) -> Result<String, String> {
        Err(NOT_MAC.into())
    }
    pub fn key(_name: &str) -> Result<String, String> {
        Err(NOT_MAC.into())
    }
    pub fn scroll(_direction: &str, _element: Option<usize>) -> Result<String, String> {
        Err(NOT_MAC.into())
    }
    pub fn open_app(_name: &str) -> Result<String, String> {
        Err(NOT_MAC.into())
    }

    pub fn shot(_part: &str) -> Result<crate::look::Shot, String> {
        Err(NOT_MAC.into())
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::ffi::{CString, c_char, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    // macOS gives the permission to the app that runs this code, so `mac-mcp`
    // started from a terminal or by another agent needs it for that parent.
    const NO_ACCESS: &str = "Screen control needs Accessibility access: System Settings, Privacy & Security, Accessibility, then turn on the app that runs it (Tachyon; for mac-mcp started from a terminal or another agent, that terminal or agent) and try again. Tachyon's Preferences, Screen control has a button for it.";
    const NO_RECORDING: &str = "Tachyon needs Screen Recording to see the screen as a picture: System Settings, Privacy & Security, Screen & System Audio Recording, then turn on Tachyon and open it again.";
    /// The longest side of a picture the model gets: more costs more and
    /// shows it little more.
    const SHOT_SIDE: u32 = 1600;
    /// Time for an app to react before the screen is read again.
    const SETTLE: Duration = Duration::from_millis(400);
    const LAUNCH_SETTLE: Duration = Duration::from_millis(1500);
    const MAX_ELEMENTS: usize = 300;
    /// Nodes looked at, shown or not: a huge table must not hold the agent up.
    const MAX_VISITS: usize = 2500;
    /// Windows read, front first; the front one gets most of the budget.
    const MAX_WINDOWS: usize = 8;
    const FRONT_ELEMENTS: usize = 200;
    const BACK_ELEMENTS: usize = 60;
    const FRONT_VISITS: usize = 1600;
    const BACK_VISITS: usize = 400;
    const MAX_DEPTH: usize = 30;
    const MAX_TEXT: usize = 90;
    const MAX_OUTPUT: usize = 24_000;
    const READ_BUDGET: Duration = Duration::from_secs(8);

    // --- FFI ---

    type CFTypeRef = *const c_void;
    type CFIndex = isize;
    type Boolean = u8;
    type AXError = i32;

    const UTF8: u32 = 0x0800_0100;
    const CF_NUMBER_FLOAT64: CFIndex = 6;
    const AX_VALUE_CGPOINT: u32 = 1;
    const AX_VALUE_CGSIZE: u32 = 2;
    const AX_VALUE_ERROR: u32 = 5;
    const AX_ERR_INVALID_ELEMENT: AXError = -25202;

    const HID_TAP: u32 = 0;
    const MOUSE_DOWN: u32 = 1;
    const MOUSE_UP: u32 = 2;
    const MOUSE_MOVED: u32 = 5;
    const SCROLL_PIXEL: u32 = 0;
    const KEY_RETURN: u16 = 36;
    const KEY_A: u16 = 0;

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFBooleanTrue: CFTypeRef;
        static kCFTypeArrayCallBacks: u8;
        static kCFTypeDictionaryKeyCallBacks: u8;
        static kCFTypeDictionaryValueCallBacks: u8;
        fn CFRelease(cf: CFTypeRef);
        fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
        fn CFGetTypeID(cf: CFTypeRef) -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFArrayGetTypeID() -> usize;
        fn CFBooleanGetTypeID() -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFStringCreateWithCString(alloc: CFTypeRef, s: *const c_char, enc: u32) -> CFTypeRef;
        fn CFStringGetLength(s: CFTypeRef) -> CFIndex;
        fn CFStringGetMaximumSizeForEncoding(len: CFIndex, enc: u32) -> CFIndex;
        fn CFStringGetCString(s: CFTypeRef, buf: *mut c_char, size: CFIndex, enc: u32) -> Boolean;
        fn CFBooleanGetValue(b: CFTypeRef) -> Boolean;
        fn CFNumberGetValue(n: CFTypeRef, ty: CFIndex, out: *mut c_void) -> Boolean;
        fn CFArrayCreate(
            alloc: CFTypeRef,
            values: *const CFTypeRef,
            n: CFIndex,
            callbacks: *const c_void,
        ) -> CFTypeRef;
        fn CFArrayGetCount(a: CFTypeRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(a: CFTypeRef, i: CFIndex) -> CFTypeRef;
        fn CFDictionaryCreate(
            alloc: CFTypeRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            n: CFIndex,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFTypeRef;
        fn CFDictionaryGetValue(d: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        static kCGWindowOwnerPID: CFTypeRef;
        static kCGWindowLayer: CFTypeRef;
        static kCGWindowBounds: CFTypeRef;
        static kCGWindowAlpha: CFTypeRef;
        fn CGWindowListCopyWindowInfo(option: u32, relative_to: u32) -> CFTypeRef;
        fn CGPreflightScreenCaptureAccess() -> bool;
        fn CGRequestScreenCaptureAccess() -> bool;
        fn CGGetActiveDisplayList(max: u32, displays: *mut u32, count: *mut u32) -> i32;
        fn CGDisplayBounds(display: u32) -> CGRect;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    unsafe extern "C" {
        fn proc_pidpath(pid: i32, buf: *mut c_void, size: u32) -> i32;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        static kAXTrustedCheckOptionPrompt: CFTypeRef;
        fn AXIsProcessTrustedWithOptions(options: CFTypeRef) -> Boolean;
        fn AXUIElementCreateSystemWide() -> CFTypeRef;
        fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
        fn AXUIElementGetPid(el: CFTypeRef, pid: *mut i32) -> AXError;
        fn AXUIElementSetMessagingTimeout(el: CFTypeRef, secs: f32) -> AXError;
        fn AXUIElementCopyAttributeValue(
            el: CFTypeRef,
            attr: CFTypeRef,
            out: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementCopyMultipleAttributeValues(
            el: CFTypeRef,
            attrs: CFTypeRef,
            options: u32,
            out: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementIsAttributeSettable(
            el: CFTypeRef,
            attr: CFTypeRef,
            out: *mut Boolean,
        ) -> AXError;
        fn AXUIElementSetAttributeValue(el: CFTypeRef, attr: CFTypeRef, v: CFTypeRef) -> AXError;
        fn AXUIElementCopyActionNames(el: CFTypeRef, out: *mut CFTypeRef) -> AXError;
        fn AXUIElementPerformAction(el: CFTypeRef, action: CFTypeRef) -> AXError;
        fn AXValueGetTypeID() -> usize;
        fn AXValueGetType(v: CFTypeRef) -> u32;
        fn AXValueGetValue(v: CFTypeRef, ty: u32, out: *mut c_void) -> Boolean;

        fn CGEventCreateKeyboardEvent(src: CFTypeRef, key: u16, down: bool) -> CFTypeRef;
        fn CGEventKeyboardSetUnicodeString(ev: CFTypeRef, len: usize, s: *const u16);
        fn CGEventSetFlags(ev: CFTypeRef, flags: u64);
        fn CGEventCreateMouseEvent(
            src: CFTypeRef,
            kind: u32,
            at: CGPoint,
            button: u32,
        ) -> CFTypeRef;
        fn CGEventCreateScrollWheelEvent2(
            src: CFTypeRef,
            units: u32,
            count: u32,
            w1: i32,
            w2: i32,
            w3: i32,
        ) -> CFTypeRef;
        fn CGEventPost(tap: u32, ev: CFTypeRef);
    }

    // --- owned CoreFoundation values ---

    /// One retain count on a CF object, released on drop.
    #[derive(Debug)]
    struct Cf(CFTypeRef);

    // SAFETY: AXUIElement and CF values are immutable, thread-safe handles.
    unsafe impl Send for Cf {}

    impl Cf {
        /// Takes a +1 reference from a Create/Copy call.
        fn owned(p: CFTypeRef) -> Option<Cf> {
            (!p.is_null()).then(|| Cf(p))
        }
        /// Retains a borrowed (Get rule) reference.
        fn retained(p: CFTypeRef) -> Cf {
            // SAFETY: callers pass a live CF object they borrow.
            Cf(unsafe { CFRetain(p) })
        }
    }

    impl Clone for Cf {
        fn clone(&self) -> Cf {
            Cf::retained(self.0)
        }
    }

    impl Drop for Cf {
        fn drop(&mut self) {
            // SAFETY: we own one retain count.
            unsafe { CFRelease(self.0) }
        }
    }

    fn cfstr(s: &str) -> Cf {
        let c = CString::new(s.replace('\0', "")).unwrap_or_default();
        // SAFETY: `c` is a valid C string for the call; the result is a +1 CFString.
        Cf::owned(unsafe { CFStringCreateWithCString(std::ptr::null(), c.as_ptr(), UTF8) })
            .expect("CFStringCreateWithCString")
    }

    // Decoders of borrowed values. Each checks the CF type first.

    fn is_type(v: CFTypeRef, id: usize) -> bool {
        // SAFETY: `v` is a live CF object.
        !v.is_null() && unsafe { CFGetTypeID(v) } == id
    }

    fn as_string(v: CFTypeRef) -> Option<String> {
        // SAFETY: type ids are plain queries.
        if !is_type(v, unsafe { CFStringGetTypeID() }) {
            return None;
        }
        // SAFETY: `v` is a CFString; the buffer is sized for the worst case plus NUL.
        unsafe {
            let max = CFStringGetMaximumSizeForEncoding(CFStringGetLength(v), UTF8) + 1;
            let mut buf = vec![0u8; max as usize];
            if CFStringGetCString(v, buf.as_mut_ptr().cast(), max, UTF8) == 0 {
                return None;
            }
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            buf.truncate(end);
            String::from_utf8(buf).ok()
        }
    }

    /// A CFBoolean or CFNumber as a number.
    fn as_num(v: CFTypeRef) -> Option<f64> {
        // SAFETY: type ids are plain queries; each getter gets the type it checked.
        unsafe {
            if is_type(v, CFBooleanGetTypeID()) {
                return Some(f64::from(CFBooleanGetValue(v)));
            }
            if is_type(v, CFNumberGetTypeID()) {
                let mut out = 0f64;
                let ok = CFNumberGetValue(v, CF_NUMBER_FLOAT64, (&raw mut out).cast());
                return (ok != 0).then_some(out);
            }
        }
        None
    }

    fn as_ax<T: Default>(v: CFTypeRef, ty: u32) -> Option<T> {
        // SAFETY: `T` is the C struct that `ty` names (CGPoint or CGSize).
        unsafe {
            if v.is_null() || CFGetTypeID(v) != AXValueGetTypeID() || AXValueGetType(v) != ty {
                return None;
            }
            let mut out = T::default();
            (AXValueGetValue(v, ty, (&raw mut out).cast()) != 0).then_some(out)
        }
    }

    // --- Accessibility attribute access ---

    fn copy_attr(el: CFTypeRef, name: &str) -> Result<Cf, AXError> {
        let key = cfstr(name);
        let mut out: CFTypeRef = std::ptr::null();
        // SAFETY: `out` receives a +1 value on success only.
        let e = unsafe { AXUIElementCopyAttributeValue(el, key.0, &mut out) };
        if e != 0 {
            return Err(e);
        }
        Cf::owned(out).ok_or(-1)
    }

    fn attr_string(el: CFTypeRef, name: &str) -> Option<String> {
        copy_attr(el, name).ok().and_then(|v| as_string(v.0))
    }

    fn set_attr(el: CFTypeRef, name: &str, value: CFTypeRef) -> bool {
        let key = cfstr(name);
        // SAFETY: both CF values live across the call.
        unsafe { AXUIElementSetAttributeValue(el, key.0, value) == 0 }
    }

    fn settable(el: CFTypeRef, name: &str) -> bool {
        let key = cfstr(name);
        let mut out: Boolean = 0;
        // SAFETY: `out` is a valid Boolean.
        unsafe { AXUIElementIsAttributeSettable(el, key.0, &mut out) == 0 && out != 0 }
    }

    fn frame(el: CFTypeRef) -> Option<Rect> {
        let p = as_ax::<CGPoint>(copy_attr(el, "AXPosition").ok()?.0, AX_VALUE_CGPOINT)?;
        let s = as_ax::<CGSize>(copy_attr(el, "AXSize").ok()?.0, AX_VALUE_CGSIZE)?;
        Some(Rect {
            x: p.x,
            y: p.y,
            w: s.width,
            h: s.height,
        })
    }

    fn actions(el: CFTypeRef) -> Vec<String> {
        let mut out: CFTypeRef = std::ptr::null();
        // SAFETY: `out` receives a +1 CFArray on success only.
        if unsafe { AXUIElementCopyActionNames(el, &mut out) } != 0 {
            return Vec::new();
        }
        let Some(arr) = Cf::owned(out) else {
            return Vec::new();
        };
        array_items(arr.0)
            .into_iter()
            .filter_map(as_string)
            .collect()
    }

    /// Borrowed items of a CFArray; valid while the array lives.
    fn array_items(a: CFTypeRef) -> Vec<CFTypeRef> {
        // SAFETY: type id query; index stays within the count.
        unsafe {
            if !is_type(a, CFArrayGetTypeID()) {
                return Vec::new();
            }
            (0..CFArrayGetCount(a))
                .map(|i| CFArrayGetValueAtIndex(a, i))
                .collect()
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
    }

    impl Rect {
        fn center(&self) -> CGPoint {
            CGPoint {
                x: self.x + self.w / 2.0,
                y: self.y + self.h / 2.0,
            }
        }
        fn meets(&self, o: &Rect) -> bool {
            self.x < o.x + o.w
                && self.x + self.w > o.x
                && self.y < o.y + o.h
                && self.y + self.h > o.y
        }
        /// Whether `o` lies wholly inside this one.
        fn holds(&self, o: &Rect) -> bool {
            o.x >= self.x
                && o.y >= self.y
                && o.x + o.w <= self.x + self.w
                && o.y + o.h <= self.y + self.h
        }
        /// The same place, give or take a point of rounding.
        fn same(&self, o: &Rect) -> bool {
            [(self.x, o.x), (self.y, o.y), (self.w, o.w), (self.h, o.h)]
                .iter()
                .all(|(a, b)| (a - b).abs() < 2.0)
        }
    }

    // --- a node, fetched with one IPC round trip ---

    // Indexes into ATTRS.
    const ATTRS: [&str; 13] = [
        "AXRole",
        "AXSubrole",
        "AXTitle",
        "AXDescription",
        "AXValue",
        "AXPlaceholderValue",
        "AXHelp",
        "AXPosition",
        "AXSize",
        "AXEnabled",
        "AXFocused",
        "AXSelected",
        "AXChildren",
    ];
    const A_ROLE: usize = 0;
    const A_SUBROLE: usize = 1;
    const A_TITLE: usize = 2;
    const A_DESC: usize = 3;
    const A_VALUE: usize = 4;
    const A_PLACEHOLDER: usize = 5;
    const A_HELP: usize = 6;
    const A_POS: usize = 7;
    const A_SIZE: usize = 8;
    const A_ENABLED: usize = 9;
    const A_FOCUSED: usize = 10;
    const A_SELECTED: usize = 11;
    const A_CHILDREN: usize = 12;

    struct Node {
        vals: Cf,
    }

    impl Node {
        /// The attribute at `i`, or None when the element has none (the API
        /// puts an error value in its place).
        fn get(&self, i: usize) -> Option<CFTypeRef> {
            // SAFETY: `i` is below ATTRS.len(), the array's length.
            unsafe {
                let v = CFArrayGetValueAtIndex(self.vals.0, i as CFIndex);
                if v.is_null()
                    || (CFGetTypeID(v) == AXValueGetTypeID() && AXValueGetType(v) == AX_VALUE_ERROR)
                {
                    return None;
                }
                Some(v)
            }
        }
        fn string(&self, i: usize) -> Option<String> {
            self.get(i)
                .and_then(as_string)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        }
        fn num(&self, i: usize) -> Option<f64> {
            self.get(i).and_then(as_num)
        }
        fn flag(&self, i: usize) -> Option<bool> {
            self.num(i).map(|n| n != 0.0)
        }
        fn rect(&self) -> Option<Rect> {
            let p = as_ax::<CGPoint>(self.get(A_POS)?, AX_VALUE_CGPOINT)?;
            let s = as_ax::<CGSize>(self.get(A_SIZE)?, AX_VALUE_CGSIZE)?;
            Some(Rect {
                x: p.x,
                y: p.y,
                w: s.width,
                h: s.height,
            })
        }
        /// Borrowed from this node's array.
        fn children(&self) -> Vec<CFTypeRef> {
            self.get(A_CHILDREN).map(array_items).unwrap_or_default()
        }
    }

    // --- words for roles ---

    #[derive(PartialEq, Clone, Copy, Debug)]
    enum Kind {
        Text,
        Action,
        Field,
        List,
        Image,
        Plain,
    }

    fn classify(role: &str, sub: &str) -> (String, Kind) {
        let (w, k) = match (role, sub) {
            ("AXStaticText" | "AXHeading", _) => ("text", Kind::Text),
            ("AXButton" | "AXDisclosureTriangle", _) => ("button", Kind::Action),
            ("AXPopUpButton" | "AXMenuButton", _) => ("menu button", Kind::Action),
            ("AXLink", _) => ("link", Kind::Action),
            ("AXCheckBox", "AXSwitch") => ("switch", Kind::Action),
            ("AXCheckBox", _) => ("checkbox", Kind::Action),
            ("AXRadioButton", "AXTabButton") | ("AXTab", _) => ("tab", Kind::Action),
            ("AXRadioButton", _) => ("radio button", Kind::Action),
            ("AXMenuItem" | "AXMenuBarItem", _) => ("menu item", Kind::Action),
            ("AXSlider", _) => ("slider", Kind::Action),
            ("AXIncrementor", _) => ("stepper", Kind::Action),
            ("AXColorWell" | "AXDockItem", _) => ("button", Kind::Action),
            ("AXTextField" | "AXTextArea" | "AXComboBox" | "AXSearchField", _) => {
                ("field", Kind::Field)
            }
            ("AXList" | "AXTable" | "AXOutline" | "AXBrowser", _) => ("list", Kind::List),
            ("AXScrollArea", _) => ("scroll area", Kind::List),
            ("AXImage", _) => ("image", Kind::Image),
            ("AXRow", _) => ("row", Kind::Plain),
            ("AXCell", _) => ("cell", Kind::Plain),
            _ => {
                return (
                    role.strip_prefix("AX").unwrap_or(role).to_lowercase(),
                    Kind::Plain,
                );
            }
        };
        (w.to_string(), k)
    }

    /// One line of text for the agent: no newlines, bounded.
    fn clean(s: &str) -> String {
        let one: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if one.chars().count() > MAX_TEXT {
            let mut t: String = one.chars().take(MAX_TEXT - 2).collect();
            t.push_str("..");
            t
        } else {
            one
        }
    }

    // --- the screen, as text ---

    struct Walk {
        names: Cf,
        out: String,
        els: Vec<Cf>,
        visits: usize,
        deadline: Instant,
        bounds: Option<Rect>,
        /// Windows in front of the one read: what they cover is not shown.
        covered: Vec<Cover>,
        /// The app whose window is read.
        pid: i32,
        /// Where the window being read stops: elements and visits so far.
        el_limit: usize,
        visit_limit: usize,
        cut: bool,
    }

    /// A window in front. One with no Accessibility window of its own, such
    /// as a sheet, holds its app's elements: it hides only other apps' windows.
    struct Cover {
        place: Rect,
        except: Option<i32>,
    }

    impl Walk {
        fn hidden(&self, r: &Rect) -> bool {
            self.covered
                .iter()
                .any(|c| c.except != Some(self.pid) && c.place.holds(r))
        }

        fn fetch(&self, el: CFTypeRef) -> Option<Node> {
            let mut out: CFTypeRef = std::ptr::null();
            // SAFETY: `out` receives a +1 CFArray on success only.
            let e =
                unsafe { AXUIElementCopyMultipleAttributeValues(el, self.names.0, 0, &mut out) };
            if e != 0 {
                return None;
            }
            Cf::owned(out).map(|vals| Node { vals })
        }

        fn spent(&mut self, depth: usize) -> bool {
            if self.els.len() >= self.el_limit
                || self.visits >= self.visit_limit
                || Instant::now() > self.deadline
            {
                self.cut = true;
            }
            // Too deep ends this branch only: its siblings are still read.
            self.cut || depth > MAX_DEPTH
        }

        /// The texts inside an element with none of its own, such as a row.
        fn inner(&mut self, children: &[CFTypeRef], depth: usize, out: &mut String) {
            if depth > 4 {
                return;
            }
            for &c in children {
                // Each fetch is a round trip to the app: they count against the read's budget.
                if out.chars().count() > MAX_TEXT
                    || self.visits >= self.visit_limit
                    || Instant::now() > self.deadline
                {
                    return;
                }
                self.visits += 1;
                let Some(n) = self.fetch(c) else { continue };
                let t = n
                    .string(A_TITLE)
                    .or_else(|| n.string(A_DESC))
                    .or_else(|| n.string(A_VALUE));
                match t {
                    Some(t) => {
                        if !out.is_empty() {
                            out.push_str(" | ");
                        }
                        out.push_str(&t);
                    }
                    None => self.inner(&n.children(), depth + 1, out),
                }
            }
        }

        fn visit(&mut self, el: CFTypeRef, depth: usize, quiet: bool) {
            if self.spent(depth) {
                return;
            }
            self.visits += 1;
            let Some(n) = self.fetch(el) else { return };
            // Zero-size and offscreen elements: hidden tabs, scrolled-away rows.
            let Some(r) = n.rect().filter(|r| r.w > 0.0 && r.h > 0.0) else {
                return;
            };
            if self.bounds.is_some_and(|b| !r.meets(&b)) || self.hidden(&r) {
                return;
            }
            let role = n.string(A_ROLE).unwrap_or_default();
            let sub = n.string(A_SUBROLE).unwrap_or_default();
            let (word, kind) = classify(&role, &sub);
            let secure = sub == "AXSecureTextField";
            let children = n.children();

            let value_text = if secure { None } else { n.string(A_VALUE) };
            let mut name = match kind {
                Kind::Text => n
                    .string(A_TITLE)
                    .or_else(|| n.string(A_DESC))
                    .or_else(|| value_text.clone()),
                Kind::Field => n
                    .string(A_TITLE)
                    .or_else(|| n.string(A_DESC))
                    .or_else(|| n.string(A_PLACEHOLDER)),
                Kind::Action => n
                    .string(A_TITLE)
                    .or_else(|| n.string(A_DESC))
                    .or_else(|| value_text.clone().filter(|_| word != "slider"))
                    .or_else(|| n.string(A_HELP)),
                _ => n.string(A_TITLE).or_else(|| n.string(A_DESC)),
            }
            .unwrap_or_default();
            if name.is_empty() && kind == Kind::Action {
                let mut s = String::new();
                self.inner(&children, 0, &mut s);
                name = s;
            }
            let named = !name.is_empty();

            let show = match kind {
                Kind::Field | Kind::List => true,
                Kind::Action => named,
                Kind::Text | Kind::Image | Kind::Plain => named && !quiet,
            };
            if show {
                self.els.push(Cf::retained(el));
                let mut line = format!("[{}] {word}", self.els.len());
                if named {
                    line.push_str(&format!(" \"{}\"", clean(&name)));
                }
                let mut state: Vec<&str> = Vec::new();
                match kind {
                    Kind::Field => {
                        if secure {
                            state.push("password");
                        } else if let Some(v) = value_text.as_ref().filter(|v| **v != name) {
                            line.push_str(&format!(" = \"{}\"", clean(v)));
                        }
                        state.push(if settable(el, "AXValue") {
                            "editable"
                        } else {
                            "read-only"
                        });
                    }
                    Kind::Action => {
                        if word == "checkbox" || word == "switch" {
                            match n.num(A_VALUE) {
                                Some(1.0) => state.push("checked"),
                                Some(2.0) => state.push("mixed"),
                                Some(_) => state.push("unchecked"),
                                None => {}
                            }
                        } else if word == "slider"
                            && let Some(v) = n.num(A_VALUE)
                        {
                            line.push_str(&format!(" = {v}"));
                        }
                    }
                    _ => {}
                }
                if n.flag(A_SELECTED) == Some(true) {
                    state.push("selected");
                }
                if n.flag(A_FOCUSED) == Some(true) {
                    state.push("focused");
                }
                if n.flag(A_ENABLED) == Some(false) {
                    state.push("disabled");
                }
                if !state.is_empty() {
                    line.push_str(&format!(" ({})", state.join(", ")));
                }
                line.push('\n');
                self.out.push_str(&line);
                if self.out.len() > MAX_OUTPUT {
                    self.cut = true;
                    return;
                }
            }
            // Texts inside an action are in its name already.
            let hush = quiet || (kind == Kind::Action && named);
            if kind != Kind::Text {
                for c in children {
                    self.visit(c, depth + 1, hush);
                }
            }
        }
    }

    // --- shared state: the elements of the last read ---

    struct State {
        els: Vec<Cf>,
        /// The front window read last, and its app.
        window: Option<Rect>,
        front: Option<i32>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        els: Vec::new(),
        window: None,
        front: None,
    });

    fn state() -> MutexGuard<'static, State> {
        STATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this process may use the Accessibility API; with `prompt`, asks
    /// macOS to show its permission dialog when it may not.
    fn trusted(prompt: bool) -> bool {
        if !prompt {
            // SAFETY: a null options dictionary is allowed.
            return unsafe { AXIsProcessTrustedWithOptions(std::ptr::null()) } != 0;
        }
        // SAFETY: the dictionary is built from live values with the standard
        // CF callbacks, used for the call, then released.
        unsafe {
            let keys = [kAXTrustedCheckOptionPrompt];
            let vals = [kCFBooleanTrue];
            let d = CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                vals.as_ptr(),
                1,
                (&raw const kCFTypeDictionaryKeyCallBacks).cast(),
                (&raw const kCFTypeDictionaryValueCallBacks).cast(),
            );
            let ok = AXIsProcessTrustedWithOptions(d) != 0;
            if !d.is_null() {
                CFRelease(d);
            }
            ok
        }
    }

    fn guard() -> Result<(), String> {
        if trusted(false) {
            return Ok(());
        }
        // Without a request macOS never lists the app under Accessibility,
        // so the refusal could not be acted on. Once per run: the dialog does
        // not come back after a refusal and would only interrupt the agent.
        static ASKED: AtomicBool = AtomicBool::new(false);
        if !ASKED.swap(true, Ordering::Relaxed) {
            trusted(true);
        }
        Err(NO_ACCESS.into())
    }

    /// (Accessibility, Screen Recording) as granted now; asks for nothing.
    pub fn access() -> (bool, bool) {
        // SAFETY: no arguments; it only asks the system.
        (trusted(false), unsafe { CGPreflightScreenCaptureAccess() })
    }

    /// Shows the permission dialog of `which` and opens its settings pane.
    pub fn request(which: &str) -> Result<(), String> {
        let pane = match which {
            "accessibility" => {
                trusted(true);
                "Privacy_Accessibility"
            }
            "screen_recording" => {
                // SAFETY: no arguments; it shows the dialog and returns.
                unsafe { CGRequestScreenCaptureAccess() };
                "Privacy_ScreenCapture"
            }
            other => return Err(format!("unknown permission {other}")),
        };
        std::process::Command::new("open")
            .arg(format!(
                "x-apple.systempreferences:com.apple.preference.security?{pane}"
            ))
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("cannot open System Settings: {e}"))
    }

    fn system_wide() -> Cf {
        // SAFETY: returns a +1 element.
        let s = Cf::owned(unsafe { AXUIElementCreateSystemWide() }).expect("system-wide element");
        // A hung app must not hang the agent; this sets the default for all elements.
        // SAFETY: `s` is live.
        unsafe { AXUIElementSetMessagingTimeout(s.0, 1.5) };
        s
    }

    fn pid_of(el: CFTypeRef) -> Option<i32> {
        let mut pid = 0;
        // SAFETY: `el` is live; `pid` is written on success only.
        (unsafe { AXUIElementGetPid(el, &mut pid) } == 0).then_some(pid)
    }

    /// Whether `pid` is Tachyon: this process, or the app when this is its
    /// `mac-mcp` helper, which is the same executable.
    fn ours(pid: i32) -> bool {
        static EXE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        if pid == std::process::id() as i32 {
            return true;
        }
        let Some(exe) = EXE.get_or_init(|| std::env::current_exe().ok()?.canonicalize().ok())
        else {
            return false;
        };
        let mut buf = [0u8; 4096];
        // SAFETY: `buf` is writable for its whole length; the call writes at most that.
        let n = unsafe { proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
        n > 0
            && std::str::from_utf8(&buf[..n as usize])
                .ok()
                .and_then(|p| std::path::Path::new(p).canonicalize().ok())
                .is_some_and(|p| &p == exe)
    }

    /// Whether this process was started by the Tachyon app: an ancestor,
    /// directly or through the coding agent the app started, is this same
    /// executable. The `mac-mcp` helper refuses to serve otherwise, so no
    /// other local process can drive the screen through it.
    pub fn launched_by_app() -> bool {
        let me = std::process::id() as i32;
        let mut pid = unsafe { libc::getppid() };
        // A short chain: app, or app then agent then this helper (a sandbox or
        // a launcher may add a process or two).
        for _ in 0..16 {
            if pid <= 1 {
                return false;
            }
            if pid != me && ours(pid) {
                return true;
            }
            match parent_pid(pid) {
                Some(p) if p > 0 && p != pid => pid = p,
                _ => return false,
            }
        }
        false
    }

    /// The parent of `pid`, from `proc_pidinfo`.
    fn parent_pid(pid: i32) -> Option<i32> {
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
        // SAFETY: `info` is writable for `size` bytes and `size` is its size.
        let n = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                0,
                (&mut info as *mut libc::proc_bsdinfo).cast(),
                size,
            )
        };
        (n == size).then_some(info.pbi_ppid as i32)
    }

    /// The app in front, Tachyon itself included.
    fn frontmost_pid() -> Option<i32> {
        let sys = system_wide();
        let app = copy_attr(sys.0, "AXFocusedApplication").ok()?;
        pid_of(app.0)
    }

    /// Makes `pid` the app in front, so keys go there and not to Tachyon.
    fn bring_forward(pid: i32) {
        if frontmost_pid() == Some(pid) {
            return;
        }
        // SAFETY: returns a +1 element, or null for a gone app.
        if let Some(app) = Cf::owned(unsafe { AXUIElementCreateApplication(pid) }) {
            // SAFETY: a constant exported by CoreFoundation.
            set_attr(app.0, "AXFrontmost", unsafe { kCFBooleanTrue });
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    /// Keys without an element go to the app in front: when that is Tachyon
    /// (its panel was just used), to the app read in front instead.
    fn keys_to_front(st: &State) {
        if frontmost_pid().is_some_and(ours)
            && let Some(p) = st.front
        {
            bring_forward(p);
        }
    }

    /// The other apps' windows on the screen, front first: pid and place.
    fn screen_windows() -> Vec<(i32, Rect)> {
        const ON_SCREEN_ONLY: u32 = 1;
        const NO_DESKTOP: u32 = 1 << 4;
        // SAFETY: returns a +1 CFArray of CFDictionary, or null.
        let Some(list) =
            Cf::owned(unsafe { CGWindowListCopyWindowInfo(ON_SCREEN_ONLY | NO_DESKTOP, 0) })
        else {
            return Vec::new();
        };
        let num = |d: CFTypeRef, k: CFTypeRef| {
            // SAFETY: `d` is a live dictionary; the value is borrowed.
            as_num(unsafe { CFDictionaryGetValue(d, k) })
        };
        let mut out = Vec::new();
        for d in array_items(list.0) {
            // SAFETY: CoreGraphics constants, used as keys of `d`.
            let (pid, layer, alpha, bounds) = unsafe {
                (
                    num(d, kCGWindowOwnerPID),
                    num(d, kCGWindowLayer),
                    num(d, kCGWindowAlpha),
                    CFDictionaryGetValue(d, kCGWindowBounds),
                )
            };
            // Ordinary windows only: not menus, the Dock or overlays.
            if layer != Some(0.0) || alpha == Some(0.0) || bounds.is_null() {
                continue;
            }
            let Some(pid) = pid.map(|p| p as i32).filter(|p| !ours(*p)) else {
                continue;
            };
            let key = |k: &str| {
                let k = cfstr(k);
                num(bounds, k.0)
            };
            let (Some(x), Some(y), Some(w), Some(h)) =
                (key("X"), key("Y"), key("Width"), key("Height"))
            else {
                continue;
            };
            if w >= 40.0 && h >= 40.0 {
                out.push((pid, Rect { x, y, w, h }));
            }
        }
        out
    }

    /// The Accessibility window of `pid` at `place`.
    fn ax_window(app: &Cf, place: &Rect) -> Option<Cf> {
        let list = copy_attr(app.0, "AXWindows").ok()?;
        array_items(list.0)
            .into_iter()
            .find(|&w| frame(w).is_some_and(|r| r.same(place)))
            .map(Cf::retained)
    }

    /// The screen as text: each window on it, front first, with its app and
    /// its elements, each with a number for the actions. Tachyon's own
    /// windows are left out; what a window in front covers is not shown.
    pub fn read() -> Result<String, String> {
        guard()?;
        let mut st = state();
        // The previous numbers are void from here on.
        st.els.clear();
        st.window = None;
        st.front = None;
        // Sets the timeout every element below gets: a hung app must not hang the agent.
        let _sys = system_wide();
        let windows = screen_windows();
        if windows.is_empty() {
            return Ok("(no window is open on the screen; the Mac may be locked)".into());
        }
        let strs: Vec<Cf> = ATTRS.iter().map(|a| cfstr(a)).collect();
        let ptrs: Vec<CFTypeRef> = strs.iter().map(|c| c.0).collect();
        // SAFETY: the array retains its items (CFType callbacks), so `strs`
        // may be released after the call.
        let names = Cf::owned(unsafe {
            CFArrayCreate(
                std::ptr::null(),
                ptrs.as_ptr(),
                ptrs.len() as CFIndex,
                (&raw const kCFTypeArrayCallBacks).cast(),
            )
        })
        .ok_or("Could not build the attribute list.")?;
        let mut w = Walk {
            names,
            out: String::new(),
            els: Vec::new(),
            visits: 0,
            deadline: Instant::now() + READ_BUDGET,
            bounds: None,
            covered: Vec::new(),
            pid: 0,
            el_limit: 0,
            visit_limit: 0,
            cut: false,
        };
        let mut apps: Vec<(i32, Cf)> = Vec::new();
        let mut shown = 0;
        let mut left_out = 0;
        for (pid, place) in windows {
            w.pid = pid;
            let hidden = w.hidden(&place);
            let spent = w.els.len() >= MAX_ELEMENTS
                || w.visits >= MAX_VISITS
                || w.out.len() > MAX_OUTPUT
                || Instant::now() > w.deadline;
            if hidden || spent || shown >= MAX_WINDOWS {
                left_out += usize::from(!hidden);
                w.covered.push(Cover {
                    place,
                    except: None,
                });
                continue;
            }
            let app = match apps.iter().find(|(p, _)| *p == pid) {
                Some((_, a)) => a.clone(),
                None => {
                    // SAFETY: returns a +1 element, or null for a gone app.
                    let Some(a) = Cf::owned(unsafe { AXUIElementCreateApplication(pid) }) else {
                        continue;
                    };
                    apps.push((pid, a.clone()));
                    a
                }
            };
            let Some(win) = ax_window(&app, &place) else {
                w.covered.push(Cover {
                    place,
                    except: Some(pid),
                });
                continue;
            };
            let app_name = attr_string(app.0, "AXTitle").unwrap_or_else(|| "?".into());
            w.out.push_str(&format!("App: {app_name}\n"));
            if let Some(t) = attr_string(win.0, "AXTitle").filter(|t| !t.is_empty()) {
                w.out.push_str(&format!("Window: \"{}\"\n", clean(&t)));
            }
            let (els, visits) = if shown == 0 {
                (FRONT_ELEMENTS, FRONT_VISITS)
            } else {
                (BACK_ELEMENTS, BACK_VISITS)
            };
            w.el_limit = (w.els.len() + els).min(MAX_ELEMENTS);
            w.visit_limit = (w.visits + visits).min(MAX_VISITS);
            w.bounds = Some(place);
            w.cut = false;
            let before = w.els.len();
            w.visit(win.0, 0, false);
            if w.els.len() == before {
                w.out.push_str("(no text or buttons to read here)\n");
            }
            if w.cut {
                w.out
                    .push_str("(cut: scroll or open a part of this window to see the rest)\n");
            }
            if shown == 0 {
                st.window = Some(place);
                st.front = Some(pid);
            }
            shown += 1;
            w.covered.push(Cover {
                place,
                except: None,
            });
        }
        let mut text = w.out;
        if shown == 0 {
            text.push_str("(the windows on the screen could not be read)\n");
        }
        if left_out > 0 {
            text.push_str(&format!(
                "({left_out} more windows behind these were not read)\n"
            ));
        }
        st.els = w.els;
        Ok(text.trim_end().to_string())
    }

    /// The displays, by where they are.
    fn displays() -> Vec<Rect> {
        let mut ids = [0u32; 16];
        let mut n = 0u32;
        // SAFETY: `ids` holds `ids.len()` displays; `n` gets how many were written.
        if unsafe { CGGetActiveDisplayList(ids.len() as u32, ids.as_mut_ptr(), &mut n) } != 0 {
            return Vec::new();
        }
        ids[..n.min(16) as usize]
            .iter()
            .map(|&d| {
                // SAFETY: an id the system just listed.
                let r = unsafe { CGDisplayBounds(d) };
                Rect {
                    x: r.origin.x,
                    y: r.origin.y,
                    w: r.size.width,
                    h: r.size.height,
                }
            })
            .collect()
    }

    /// A JPEG of the display the front window is on (the main one without a
    /// window), or with `part` "window" of that window alone; Tachyon's own
    /// windows show in it where they float over the others.
    pub fn shot(part: &str) -> Result<crate::look::Shot, String> {
        // SAFETY: no arguments; it only asks the system.
        if !unsafe { CGPreflightScreenCaptureAccess() } {
            // The system's dialog shows the first time; later only the settings help.
            // SAFETY: as above.
            unsafe { CGRequestScreenCaptureAccess() };
            return Err(NO_RECORDING.into());
        }
        let front = screen_windows().into_iter().next();
        let screens = displays();
        let (area, what) = match (part, front) {
            ("window", Some((pid, r))) => {
                // SAFETY: returns a +1 element, or null for a gone app.
                let app = Cf::owned(unsafe { AXUIElementCreateApplication(pid) });
                let name = app
                    .and_then(|a| attr_string(a.0, "AXTitle"))
                    .unwrap_or_else(|| "an app".into());
                (r, format!("the window of {name}"))
            }
            (_, front) => {
                let on = front.and_then(|(_, w)| {
                    let c = w.center();
                    screens
                        .iter()
                        .copied()
                        .find(|s| c.x >= s.x && c.x < s.x + s.w && c.y >= s.y && c.y < s.y + s.h)
                });
                let area = on
                    .or_else(|| screens.first().copied())
                    .ok_or("No display was found.")?;
                (area, "the screen".to_string())
            }
        };
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "tachyon-look-{}-{}.jpg",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        // The screenshot is the user's screen: it goes as soon as it is read.
        struct Gone<'a>(&'a std::path::Path);
        impl Drop for Gone<'_> {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(self.0);
            }
        }
        let _gone = Gone(&path);
        let region = format!(
            "{},{},{},{}",
            area.x.round(),
            area.y.round(),
            area.w.round(),
            area.h.round()
        );
        let run = |cmd: &str, args: &[&std::ffi::OsStr]| -> Result<String, String> {
            let out = std::process::Command::new(cmd)
                .args(args)
                .output()
                .map_err(|e| format!("Could not run {cmd}: {e}"))?;
            if out.status.success() {
                Ok(String::from_utf8_lossy(&out.stdout).into_owned())
            } else {
                Err(format!(
                    "{cmd} failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ))
            }
        };
        let p = path.as_os_str();
        run(
            "/usr/sbin/screencapture",
            &[
                "-x".as_ref(),
                "-t".as_ref(),
                "jpg".as_ref(),
                "-R".as_ref(),
                region.as_ref(),
                p,
            ],
        )?;
        let size = |text: &str, key: &str| {
            text.lines()
                .find_map(|l| l.trim().strip_prefix(key)?.trim().parse::<u32>().ok())
        };
        let dims = run(
            "/usr/bin/sips",
            &[
                "-g".as_ref(),
                "pixelWidth".as_ref(),
                "-g".as_ref(),
                "pixelHeight".as_ref(),
                p,
            ],
        )?;
        let (mut width, mut height) = (
            size(&dims, "pixelWidth:").unwrap_or(0),
            size(&dims, "pixelHeight:").unwrap_or(0),
        );
        if width.max(height) > SHOT_SIDE {
            let side = SHOT_SIDE.to_string();
            run(
                "/usr/bin/sips",
                &[
                    "-Z".as_ref(),
                    side.as_ref(),
                    "-s".as_ref(),
                    "formatOptions".as_ref(),
                    "75".as_ref(),
                    p,
                    "--out".as_ref(),
                    p,
                ],
            )?;
            let scale = SHOT_SIDE as f64 / width.max(height) as f64;
            (width, height) = (
                (width as f64 * scale).round() as u32,
                (height as f64 * scale).round() as u32,
            );
        }
        let jpeg =
            std::fs::read(&path).map_err(|e| format!("Could not read the screenshot: {e}"))?;
        if jpeg.is_empty() {
            return Err("The screenshot came out empty.".into());
        }
        Ok(crate::look::Shot {
            jpeg,
            width,
            height,
            what,
        })
    }

    fn element(st: &State, n: usize) -> Result<Cf, String> {
        if st.els.is_empty() {
            return Err("Look at the screen first (screen_read).".into());
        }
        let el = st.els.get(n.wrapping_sub(1)).ok_or_else(|| {
            format!("There is no element [{n}] on the last screen; look at the screen again.")
        })?;
        match copy_attr(el.0, "AXRole") {
            Err(AX_ERR_INVALID_ELEMENT) => Err(format!(
                "Element [{n}] is gone: the screen changed. Look at the screen again."
            )),
            _ => Ok(el.clone()),
        }
    }

    // --- synthetic input ---

    fn post(ev: Cf) {
        // SAFETY: `ev` is a live event.
        unsafe { CGEventPost(HID_TAP, ev.0) }
    }

    fn mouse(kind: u32, at: CGPoint) -> Result<(), String> {
        // SAFETY: a null source is allowed; the result is a +1 event.
        let ev = Cf::owned(unsafe { CGEventCreateMouseEvent(std::ptr::null(), kind, at, 0) })
            .ok_or("Could not create a mouse event.")?;
        post(ev);
        Ok(())
    }

    fn click_at(at: CGPoint) -> Result<(), String> {
        mouse(MOUSE_MOVED, at)?;
        std::thread::sleep(Duration::from_millis(30));
        mouse(MOUSE_DOWN, at)?;
        std::thread::sleep(Duration::from_millis(30));
        mouse(MOUSE_UP, at)
    }

    fn key_event(code: u16, down: bool, flags: u64) -> Result<Cf, String> {
        // SAFETY: a null source is allowed; the result is a +1 event.
        let ev = Cf::owned(unsafe { CGEventCreateKeyboardEvent(std::ptr::null(), code, down) })
            .ok_or("Could not create a key event.")?;
        // SAFETY: `ev` is live.
        unsafe { CGEventSetFlags(ev.0, flags) };
        Ok(ev)
    }

    fn press(code: u16, flags: u64) -> Result<(), String> {
        post(key_event(code, true, flags)?);
        post(key_event(code, false, flags)?);
        Ok(())
    }

    /// Types text as unicode key events, whatever the keyboard layout.
    fn type_unicode(text: &str) -> Result<(), String> {
        for (i, line) in text.split('\n').enumerate() {
            if i > 0 {
                press(KEY_RETURN, 0)?;
            }
            let units: Vec<u16> = line.encode_utf16().collect();
            // Some apps drop the tail of a long string in one event; a chunk never
            // ends between the two halves of a surrogate pair.
            let mut chunks = Vec::new();
            let mut rest = &units[..];
            while !rest.is_empty() {
                let mut n = rest.len().min(16);
                if n < rest.len() && (0xD800..0xDC00).contains(&rest[n - 1]) {
                    n -= 1;
                }
                chunks.push(&rest[..n]);
                rest = &rest[n..];
            }
            for chunk in chunks {
                for down in [true, false] {
                    let ev = key_event(0, down, 0)?;
                    // SAFETY: `chunk` outlives the call, which copies it.
                    unsafe { CGEventKeyboardSetUnicodeString(ev.0, chunk.len(), chunk.as_ptr()) };
                    post(ev);
                }
                std::thread::sleep(Duration::from_millis(4));
            }
        }
        Ok(())
    }

    const SHIFT: u64 = 0x2_0000;
    const CTRL: u64 = 0x4_0000;
    const ALT: u64 = 0x8_0000;
    const CMD: u64 = 0x10_0000;

    /// ANSI virtual key codes.
    #[rustfmt::skip]
    fn key_code(k: &str) -> Option<u16> {
        Some(match k {
            "a" => 0, "s" => 1, "d" => 2, "f" => 3, "h" => 4, "g" => 5, "z" => 6, "x" => 7,
            "c" => 8, "v" => 9, "b" => 11, "q" => 12, "w" => 13, "e" => 14, "r" => 15,
            "y" => 16, "t" => 17, "1" => 18, "2" => 19, "3" => 20, "4" => 21, "6" => 22,
            "5" => 23, "=" => 24, "9" => 25, "7" => 26, "-" => 27, "8" => 28, "0" => 29,
            "]" => 30, "o" => 31, "u" => 32, "[" => 33, "i" => 34, "p" => 35, "l" => 37,
            "j" => 38, "'" => 39, "k" => 40, ";" => 41, "\\" => 42, "," => 43, "/" => 44,
            "n" => 45, "m" => 46, "." => 47, "`" => 50, "return" | "enter" => 36, "tab" => 48,
            "space" => 49, "delete" | "backspace" => 51, "escape" | "esc" => 53,
            "forwarddelete" => 117, "home" => 115, "end" => 119, "pageup" => 116,
            "pagedown" => 121, "left" => 123, "right" => 124, "down" => 125, "up" => 126,
            "f1" => 122, "f2" => 120, "f3" => 99, "f4" => 118, "f5" => 96, "f6" => 97,
            "f7" => 98, "f8" => 100, "f9" => 101, "f10" => 109, "f11" => 103, "f12" => 111,
            _ => return None,
        })
    }

    /// `cmd+shift+t` to a key code and modifier flags.
    fn parse_key(name: &str) -> Result<(u16, u64), String> {
        let lower = name.trim().to_lowercase();
        // A lone "+" is the key itself on some layouts; there is no code for it.
        let parts: Vec<&str> = lower.split('+').map(str::trim).collect();
        let (last, mods) = parts.split_last().ok_or("Name a key to press.")?;
        let mut flags = 0u64;
        for m in mods {
            flags |= match *m {
                "cmd" | "command" | "meta" | "super" => CMD,
                "shift" => SHIFT,
                "alt" | "option" | "opt" => ALT,
                "ctrl" | "control" => CTRL,
                other => {
                    return Err(format!(
                        "Unknown modifier \"{other}\"; use cmd, shift, alt or ctrl."
                    ));
                }
            };
        }
        let code = key_code(last).ok_or_else(|| {
            format!("Unknown key \"{last}\"; use a letter or digit, return, escape, tab, space, delete, an arrow, home, end, pageup, pagedown or f1 to f12, with cmd+, shift+, alt+, ctrl+.")
        })?;
        Ok((code, flags))
    }

    // --- actions ---

    fn settle_and_read(wait: Duration) -> Result<String, String> {
        std::thread::sleep(wait);
        read()
    }

    pub fn click(n: usize) -> Result<String, String> {
        guard()?;
        {
            let st = state();
            let el = element(&st, n)?;
            let pressed = actions(el.0).iter().any(|a| a == "AXPress") && {
                let a = cfstr("AXPress");
                // SAFETY: both values are live.
                unsafe { AXUIElementPerformAction(el.0, a.0) == 0 }
            };
            if !pressed {
                let at = frame(el.0)
                    .map(|r| r.center())
                    .ok_or_else(|| format!("Element [{n}] has no place on the screen to click."))?;
                click_at(at)?;
            }
        }
        settle_and_read(SETTLE)
    }

    pub fn type_text(element_no: Option<usize>, text: &str, enter: bool) -> Result<String, String> {
        guard()?;
        {
            let st = state();
            if let Some(n) = element_no {
                let el = element(&st, n)?;
                if let Some(p) = pid_of(el.0) {
                    bring_forward(p);
                }
                // SAFETY: a constant exported by CoreFoundation.
                set_attr(el.0, "AXFocused", unsafe { kCFBooleanTrue });
                let direct = settable(el.0, "AXValue") && {
                    let v = cfstr(text);
                    set_attr(el.0, "AXValue", v.0)
                        // Some web and Electron fields take the write and ignore it.
                        && attr_string(el.0, "AXValue").as_deref() == Some(text)
                };
                if !direct {
                    if let Some(r) = frame(el.0) {
                        click_at(r.center())?;
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    press(KEY_A, CMD)?;
                    type_unicode(text)?;
                }
            } else {
                keys_to_front(&st);
                type_unicode(text)?;
            }
            if enter {
                press(KEY_RETURN, 0)?;
            }
        }
        settle_and_read(SETTLE)
    }

    pub fn key(name: &str) -> Result<String, String> {
        guard()?;
        let (code, flags) = parse_key(name)?;
        keys_to_front(&state());
        press(code, flags)?;
        settle_and_read(SETTLE)
    }

    pub fn scroll(direction: &str, element_no: Option<usize>) -> Result<String, String> {
        guard()?;
        let (dx, dy) = match direction {
            "down" => (0, -1),
            "up" => (0, 1),
            "right" => (-1, 0),
            "left" => (1, 0),
            _ => return Err("direction must be down, up, left or right".into()),
        };
        {
            let st = state();
            let (at, span) = match element_no {
                Some(n) => {
                    let el = element(&st, n)?;
                    let r = frame(el.0)
                        .ok_or_else(|| format!("Element [{n}] has no place on the screen."))?;
                    (r.center(), if dx == 0 { r.h } else { r.w })
                }
                None => {
                    let r = st.window.ok_or("Look at the screen first (screen_read).")?;
                    (r.center(), if dx == 0 { r.h } else { r.w })
                }
            };
            // About a page, less a margin so the last rows stay in view.
            let amount = (span * 0.7).clamp(150.0, 900.0) as i32;
            // The wheel goes to the window under the pointer.
            mouse(MOUSE_MOVED, at)?;
            std::thread::sleep(Duration::from_millis(30));
            // SAFETY: a null source is allowed; the result is a +1 event.
            let ev = Cf::owned(unsafe {
                CGEventCreateScrollWheelEvent2(
                    std::ptr::null(),
                    SCROLL_PIXEL,
                    2,
                    dy * amount,
                    dx * amount,
                    0,
                )
            })
            .ok_or("Could not create a scroll event.")?;
            post(ev);
        }
        settle_and_read(SETTLE)
    }

    pub fn open_app(name: &str) -> Result<String, String> {
        let name = name.trim();
        if name.is_empty() || name.starts_with('-') {
            return Err("Name the app to open.".into());
        }
        guard()?;
        let out = std::process::Command::new("open")
            .arg("-a")
            .arg(name)
            .output()
            .map_err(|e| format!("Could not run open: {e}"))?;
        if !out.status.success() {
            let why = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if why.is_empty() {
                format!("Could not open {name}.")
            } else {
                why
            });
        }
        settle_and_read(LAUNCH_SETTLE)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn keys_parse_to_codes_and_flags() {
            assert_eq!(parse_key("return").unwrap(), (36, 0));
            assert_eq!(parse_key("Escape").unwrap(), (53, 0));
            assert_eq!(parse_key("cmd+c").unwrap(), (8, CMD));
            assert_eq!(parse_key("cmd+shift+t").unwrap(), (17, CMD | SHIFT));
            assert_eq!(parse_key("ctrl + alt + left").unwrap(), (123, CTRL | ALT));
            assert!(parse_key("cmd+nope").is_err());
            assert!(parse_key("hyper+a").is_err());
        }

        #[test]
        fn roles_get_plain_words() {
            assert_eq!(classify("AXButton", "").0, "button");
            assert_eq!(classify("AXCheckBox", "AXSwitch").0, "switch");
            assert_eq!(classify("AXRadioButton", "AXTabButton").0, "tab");
            assert_eq!(classify("AXTextArea", "").1, Kind::Field);
            assert_eq!(classify("AXGroup", "").0, "group");
            assert_eq!(classify("AXGroup", "").1, Kind::Plain);
        }

        #[test]
        fn text_is_one_bounded_line() {
            assert_eq!(clean("a\n  b\tc"), "a b c");
            let long = "x".repeat(200);
            let c = clean(&long);
            assert_eq!(c.chars().count(), MAX_TEXT);
            assert!(c.ends_with(".."));
        }

        #[test]
        fn rects_meet_only_when_they_overlap() {
            let a = Rect {
                x: 0.0,
                y: 0.0,
                w: 10.0,
                h: 10.0,
            };
            assert!(a.meets(&Rect {
                x: 5.0,
                y: 5.0,
                w: 10.0,
                h: 10.0
            }));
            assert!(!a.meets(&Rect {
                x: 10.0,
                y: 0.0,
                w: 5.0,
                h: 5.0
            }));
        }

        #[test]
        fn a_window_in_front_hides_what_it_covers() {
            let front = Rect {
                x: 0.0,
                y: 0.0,
                w: 100.0,
                h: 100.0,
            };
            let inside = Rect {
                x: 10.0,
                y: 10.0,
                w: 20.0,
                h: 20.0,
            };
            let across = Rect {
                x: 90.0,
                y: 10.0,
                w: 20.0,
                h: 20.0,
            };
            assert!(front.holds(&inside));
            assert!(!front.holds(&across));
            // A window's Accessibility frame and its place on the screen may differ by rounding.
            let rounded = Rect {
                x: 0.5,
                y: -0.5,
                w: 100.0,
                h: 101.0,
            };
            assert!(front.same(&rounded));
            assert!(!front.same(&inside));
        }

        #[test]
        fn tachyon_knows_its_own_processes() {
            assert!(ours(std::process::id() as i32));
            // launchd: another executable.
            assert!(!ours(1));
            assert!(!ours(-1));
        }

        #[test]
        fn element_needs_a_read_first() {
            let st = State {
                els: Vec::new(),
                window: None,
                front: None,
            };
            assert!(element(&st, 1).unwrap_err().contains("screen_read"));
        }
    }
}
