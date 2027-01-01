// AccountNames.swift
//
// What to call the signed-in player. The same rule as desktop/auth.py and the
// Android app's AccountNames.kt.
import Foundation

enum AccountNames {
    /// "Hide My Email" addresses: the part before the @ is random letters.
    private static let appleRelay = "@privaterelay.appleid.com"

    /// "Hi, Sam": the first name, else the email up to the @.
    static func greeting(name: String?, email: String?) -> String {
        let first = (name ?? "").split(whereSeparator: \.isWhitespace).first.map(String.init) ?? ""
        let address = (email ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let who: String
        if !first.isEmpty {
            who = first
        } else if address.lowercased().hasSuffix(appleRelay) {
            who = ""
        } else {
            who = String(address.prefix { $0 != "@" })
        }
        return who.isEmpty ? "Hi there" : "Hi, \(who)"
    }
}
