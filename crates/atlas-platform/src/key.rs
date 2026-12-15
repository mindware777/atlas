//! Physical keys, identified by position (scancode), not by layout.
//!
//! `W` means "the key where W is on a US layout", so WASD works on any layout.

macro_rules! keys {
    ($( $name:ident = $evdev:literal ),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[repr(u8)]
        pub enum Key { $( $name, )* }

        impl Key {
            pub const ALL: &'static [Key] = &[ $( Key::$name, )* ];
            pub const COUNT: usize = Self::ALL.len();

            /// Maps a Linux evdev key code (`linux/input-event-codes.h`).
            /// Windows set-1 scancodes share these values for the main block.
            pub fn from_evdev(code: u16) -> Option<Key> {
                match code {
                    $( $evdev => Some(Key::$name), )*
                    _ => None,
                }
            }

            pub fn name(self) -> &'static str {
                match self { $( Key::$name => stringify!($name), )* }
            }

            #[inline]
            pub fn index(self) -> usize {
                self as usize
            }
        }
    };
}

keys! {
    Escape = 1,
    Num1 = 2, Num2 = 3, Num3 = 4, Num4 = 5, Num5 = 6, Num6 = 7, Num7 = 8, Num8 = 9, Num9 = 10, Num0 = 11,
    Minus = 12, Equal = 13, Backspace = 14, Tab = 15,
    Q = 16, W = 17, E = 18, R = 19, T = 20, Y = 21, U = 22, I = 23, O = 24, P = 25,
    LeftBracket = 26, RightBracket = 27, Enter = 28, LeftCtrl = 29,
    A = 30, S = 31, D = 32, F = 33, G = 34, H = 35, J = 36, K = 37, L = 38,
    Semicolon = 39, Apostrophe = 40, Grave = 41, LeftShift = 42, Backslash = 43,
    Z = 44, X = 45, C = 46, V = 47, B = 48, N = 49, M = 50,
    Comma = 51, Period = 52, Slash = 53, RightShift = 54, NumpadMultiply = 55,
    LeftAlt = 56, Space = 57, CapsLock = 58,
    F1 = 59, F2 = 60, F3 = 61, F4 = 62, F5 = 63, F6 = 64, F7 = 65, F8 = 66, F9 = 67, F10 = 68,
    NumLock = 69, ScrollLock = 70,
    Numpad7 = 71, Numpad8 = 72, Numpad9 = 73, NumpadSubtract = 74,
    Numpad4 = 75, Numpad5 = 76, Numpad6 = 77, NumpadAdd = 78,
    Numpad1 = 79, Numpad2 = 80, Numpad3 = 81, Numpad0 = 82, NumpadDecimal = 83,
    F11 = 87, F12 = 88,
    NumpadEnter = 96, RightCtrl = 97, NumpadDivide = 98, PrintScreen = 99, RightAlt = 100,
    Home = 102, Up = 103, PageUp = 104, Left = 105, Right = 106, End = 107, Down = 108,
    PageDown = 109, Insert = 110, Delete = 111, Pause = 119,
    Hangul = 122, Hanja = 123,
    LeftSuper = 125, RightSuper = 126, Menu = 127,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evdev_roundtrip() {
        assert_eq!(Key::from_evdev(1), Some(Key::Escape));
        assert_eq!(Key::from_evdev(17), Some(Key::W));
        assert_eq!(Key::from_evdev(103), Some(Key::Up));
        assert_eq!(Key::from_evdev(0), None);
        const { assert!(Key::COUNT < 256) };
        for (i, k) in Key::ALL.iter().enumerate() {
            assert_eq!(k.index(), i);
        }
    }
}
