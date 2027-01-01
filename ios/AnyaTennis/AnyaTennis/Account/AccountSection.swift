// AccountSection.swift
//
// The top of Settings: who is signed in, log out, and deleting the account
// (Apple 5.1.1(v)). Deleting is final, so DeleteAccountView says what goes and
// what stays, and its button waits for DELETE to be typed.
import SwiftUI

struct AccountSection: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var auth: AuthService

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SectionLabel("Account")
            HStack(spacing: 12) {
                if let user = auth.user {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(title(user)).font(.headline)
                        Text(user.name != nil && !user.email.isEmpty ? user.email : "Signed in with \(user.signedInWith)")
                            .font(.subheadline).foregroundStyle(.secondary)
                    }
                    .lineLimit(1)
                    Spacer()
                    Button("Log out") { model.signOut() }.buttonStyle(.secondary)
                    Button("Delete account") { model.sheet = .deleteAccount }
                        .buttonStyle(SecondaryButtonStyle(tint: .red))
                } else {
                    Text("Sign in to make reels and to use Premium on all your devices.")
                        .font(.subheadline).foregroundStyle(.secondary)
                    Spacer()
                    Button("Sign in") { model.sheet = .signIn }.buttonStyle(.primary)
                }
            }
            if auth.isSignedIn {
                Text("Your matches and reels stay on this iPhone either way.").font(.footnote).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private func title(_ user: AccountUser) -> String {
        user.name ?? (user.email.isEmpty ? "Your Anya account" : user.email)
    }
}

/// "Are you sure?" A sheet rather than an alert: an alert on iOS 16 can't keep
/// its button off until the word is typed.
struct DeleteAccountView: View {
    static let confirmWord = "DELETE"

    static func confirms(_ typed: String) -> Bool {
        typed.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() == confirmWord
    }

    @EnvironmentObject private var model: AppModel
    @State private var typed = ""
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Scrolls: in landscape the keyboard leaves room for only a few lines.
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Delete your account?").font(Theme.display(28, .heavy))
                    Text("This is final and can't be undone.").font(.headline).foregroundStyle(.red)
                    Text("Your account, Premium and match count are deleted from our server. Your matches and reels stay on this iPhone. An App Store or Google Play subscription is not cancelled by this: cancel it in the store so you aren't charged again.")
                        .foregroundStyle(.secondary)
                    Text("Are you sure you want to delete your account? Type \(Self.confirmWord) to confirm.").font(.headline)
                }
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(24)
            }
            // Outside the scroll view, so the field and both buttons stay above the keyboard.
            VStack(alignment: .leading, spacing: 10) {
                if let error {
                    Text("Your account was not deleted. \(error)").font(.footnote).foregroundStyle(Theme.warning)
                }
                HStack(spacing: 12) {
                    TextField(Self.confirmWord, text: $typed)
                        .textInputAutocapitalization(.characters)
                        .autocorrectionDisabled()
                        .padding(10)
                        .background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .accessibilityLabel("Type \(Self.confirmWord) to confirm")
                    if busy { ProgressView() }
                    Button("Delete forever") { delete() }
                        .buttonStyle(SecondaryButtonStyle(tint: .red))
                        .disabled(!Self.confirms(typed))
                    Button("Keep my account") { model.sheet = nil }.buttonStyle(.primary)
                }
                .disabled(busy)
            }
            .padding(.horizontal, 24).padding(.vertical, 12)
        }
        .background(Theme.background.ignoresSafeArea())
        .interactiveDismissDisabled(busy)
    }

    private func delete() {
        busy = true
        error = nil
        Task {
            defer { busy = false }
            do { try await model.deleteAccount() } catch is CancellationError {
            } catch { self.error = error.localizedDescription }
        }
    }
}
