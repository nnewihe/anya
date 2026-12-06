// AccountView.swift
//
// The signed-in account: the plan and where it's billed (with the one place
// to manage it), a password for the desktop app, sign out, and deleting the
// account (Apple 5.1.1(v)).
import StoreKit
import SwiftUI

struct AccountView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var auth: AuthService
    @EnvironmentObject private var entitlements: EntitlementService

    @State private var password = ""
    @State private var confirm = ""
    @State private var passwordBusy = false
    @State private var passwordMessage: String?
    @State private var confirmDelete = false
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                header
                HStack(alignment: .top, spacing: 18) {
                    planCard
                    computerCard
                }
                HStack(spacing: 12) {
                    Button("Sign out") { model.signOut() }.buttonStyle(.secondary)
                    Spacer()
                    if busy { ProgressView() }
                    Button("Delete account", role: .destructive) { confirmDelete = true }
                        .buttonStyle(SecondaryButtonStyle(tint: .red))
                        .disabled(busy)
                }
                if let error { Text(error).font(.footnote).foregroundStyle(.red) }
            }
            .padding(24)
        }
        .scrollIndicators(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .task { await entitlements.refresh() }
        .confirmationDialog("Delete your Anya account?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete account", role: .destructive) { delete() }
            Button("Keep it", role: .cancel) {}
        } message: {
            Text("Your account, Premium status and match count are deleted from Anya's server. Your recordings and reels stay on this iPhone. Deleting the account does not cancel an App Store subscription: cancel it in Settings › your name › Subscriptions.")
        }
    }

    private var header: some View {
        HStack(spacing: 14) {
            CircleIconButton(systemImage: "xmark") { model.sheet = nil }
            VStack(alignment: .leading, spacing: 2) {
                Text("Account").font(Theme.display(28, .heavy))
                if let user = auth.user {
                    Text("\(user.email.isEmpty ? "No email" : user.email) · signed in with \(user.signedInWith)")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
            }
            Spacer()
        }
    }

    // ── plan ──────────────────────────────────────────────────────────────

    private var planCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionLabel("Plan")
            if entitlements.isPremium {
                Text(planName).font(.title3.bold())
                if let line = renewalLine { Text(line).font(.subheadline).foregroundStyle(.secondary) }
                if let source = entitlements.info?.source {
                    Text("Billed through \(source.billedThrough)").font(.subheadline)
                    manage(source)
                }
            } else {
                Text("Free").font(.title3.bold())
                Text(entitlements.statusLine).font(.subheadline).foregroundStyle(.secondary)
                Text("One match every \(AccountConfig.freeMatchDays) days gets its reel. Premium makes a reel of every match.")
                    .font(.footnote).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button("See Premium") { model.sheet = .paywall(nil) }.buttonStyle(.primary)
            }
            if entitlements.offline {
                Label("Offline: showing the last known plan.", systemImage: "wifi.slash")
                    .font(.footnote).foregroundStyle(Theme.warning)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private var planName: String {
        switch entitlements.info?.plan {
        case "a": "Premium · yearly"
        case "m": "Premium · monthly"
        default: "Premium"
        }
    }

    private var renewalLine: String? {
        guard let info = entitlements.info else { return nil }
        let date = info.currentPeriodEnd ?? info.until
        guard let date else { return nil }
        let day = date.formatted(date: .abbreviated, time: .omitted)
        switch info.source {
        case .apple, .google, .stripe: return info.cancelAtPeriodEnd ? "Ends \(day)" : "Renews \(day)"
        default: return "Until \(day)"
        }
    }

    @ViewBuilder private func manage(_ source: EntitlementInfo.Source) -> some View {
        switch source {
        case .apple:
            Button("Manage subscription") {
                Task {
                    guard let scene = UIApplication.shared.activeKeyWindow?.windowScene else { return }
                    try? await AppStore.showManageSubscriptions(in: scene)
                    await entitlements.refresh()
                }
            }
            .buttonStyle(.secondary)
        case .google:
            if let url = entitlements.info?.manageURL {
                Link("Manage in Google Play", destination: url).font(.subheadline)
            }
        case .stripe:
            Text("Manage it in the Anya app on your computer.").font(.footnote).foregroundStyle(.secondary)
        default:
            EmptyView()
        }
    }

    // ── a password for the desktop app ────────────────────────────────────

    private var computerCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            SectionLabel("Use Anya on a computer")
            Text("Sign in to Anya on your Mac or PC with \(auth.user?.email ?? "your email") and a password.")
                .font(.subheadline).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            SecureField(auth.user?.hasPassword == true ? "New password" : "Password", text: $password)
                .textContentType(.newPassword)
                .padding(10).background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            SecureField("Password again", text: $confirm)
                .textContentType(.newPassword)
                .padding(10).background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            HStack {
                Button(auth.user?.hasPassword == true ? "Change password" : "Set password") { setPassword() }
                    .buttonStyle(.primary)
                    .disabled(passwordBusy || password.isEmpty)
                if passwordBusy { ProgressView() }
            }
            if let passwordMessage {
                Text(passwordMessage).font(.footnote).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    private func setPassword() {
        guard password == confirm else { passwordMessage = "The two passwords don't match."; return }
        passwordBusy = true
        passwordMessage = nil
        Task {
            defer { passwordBusy = false }
            do {
                try await auth.setPassword(password)
                password = ""
                confirm = ""
                passwordMessage = "Done. Sign in on your computer with \(auth.user?.email ?? "your email") and this password."
            } catch {
                passwordMessage = error.localizedDescription
            }
        }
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
