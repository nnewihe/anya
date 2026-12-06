// PaywallView.swift
//
// Anya Premium, through the App Store. What guideline 3.1.2 asks a
// subscription screen to show is all here: the plan's title, length and
// price, the trial's length and what it costs after ("14 days free, then
// $39.99/year"), that it renews automatically and how to cancel, links to the
// Terms of Use and the Privacy Policy, and Restore Purchases.
//
// Never mentions gifts or the web price, and never links to the web checkout
// (3.1.1): Premium bought elsewhere simply shows up here as "You have Premium".
import StoreKit
import SwiftUI

struct PaywallView: View {
    /// Why it opened, e.g. "Your match is saved. Start your free trial to get the reel."
    var reason: String?

    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var auth: AuthService
    @EnvironmentObject private var entitlements: EntitlementService
    @EnvironmentObject private var store: Store

    @State private var selected = Store.annualID
    @State private var busy = false
    @State private var error: String?

    var body: some View {
        ScrollView {
            HStack(alignment: .top, spacing: 32) {
                pitch.frame(maxWidth: .infinity, alignment: .leading)
                VStack(spacing: 14) {
                    if !auth.isSignedIn {
                        Text("Sign in first, so Premium follows you to every device.")
                            .font(.subheadline).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading)
                        SignInView(embedded: true)
                    } else if entitlements.isPremium {
                        havePremium
                    } else {
                        plans
                    }
                }
                .frame(maxWidth: 400)
            }
            .padding(24)
        }
        .scrollIndicators(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .task {
            if store.products.isEmpty { await store.loadProducts() }
            if auth.isSignedIn && entitlements.info == nil { await entitlements.refresh() }
        }
    }

    // ── left: what Premium is ─────────────────────────────────────────────

    private var pitch: some View {
        VStack(alignment: .leading, spacing: 14) {
            CircleIconButton(systemImage: "xmark") { model.sheet = nil }
            Text("ANYA PREMIUM").font(.caption.weight(.bold)).tracking(1.6).foregroundStyle(Theme.accent).padding(.top, 6)
            Text("A reel of every match.").font(Theme.display(30, .heavy)).fixedSize(horizontal: false, vertical: true)
            if let reason {
                Label(reason, systemImage: "checkmark.circle.fill")
                    .font(.subheadline.weight(.medium)).foregroundStyle(Theme.done)
                    .fixedSize(horizontal: false, vertical: true)
            }
            VStack(alignment: .leading, spacing: 10) {
                bullet("film.stack", "Unlimited highlight reels")
                bullet("iphone.and.arrow.forward", "One account on iPhone, Android and your computer")
                bullet("lock.shield", "Your video stays on your phone")
                bullet("gift", "Free members still get 1 match every \(AccountConfig.freeMatchDays) days")
            }
            .padding(.top, 4)
        }
    }

    private func bullet(_ icon: String, _ text: String) -> some View {
        Label { Text(text).fixedSize(horizontal: false, vertical: true) } icon: {
            Image(systemName: icon).foregroundStyle(Theme.accent).frame(width: 24)
        }
    }

    // ── right: the plans ──────────────────────────────────────────────────

    private var product: Product? { store.products.first { $0.id == selected } ?? store.products.first }

    /// The free trial, if this Apple ID and this account can still take it.
    private var trial: String? {
        guard let product, store.introEligible, entitlements.info?.trialUsed != true else { return nil }
        return Store.trialText(product)
    }

    @ViewBuilder private var plans: some View {
        if store.products.isEmpty {
            VStack(spacing: 12) {
                if let loadError = store.loadError {
                    Text(loadError).font(.subheadline).foregroundStyle(.secondary)
                    Button("Try again") { Task { await store.loadProducts() } }.buttonStyle(.secondary)
                } else {
                    ProgressView()
                }
            }
            .frame(maxWidth: .infinity, minHeight: 160)
        } else {
            ForEach(store.products, id: \.id) { planRow($0) }
            if let product {
                Button { buy(product) } label: {
                    Text(trial.map { "Start \($0) free trial" } ?? "Subscribe").frame(maxWidth: .infinity)
                }
                .buttonStyle(.primary(Theme.accent, large: true))
                .disabled(busy)
                Text(trial.map { "\($0) free, then \(Store.priceLine(product))." } ?? "\(Store.priceLine(product)), renews automatically.")
                    .font(.subheadline.weight(.semibold))
                if busy { ProgressView() }
                if let error = error ?? store.message {
                    Text(error).font(.footnote).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                }
                Text(terms(product))
                    .font(.caption2).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            links
        }
    }

    private func planRow(_ product: Product) -> some View {
        let isSelected = product.id == (self.product?.id ?? selected)
        return Button { selected = product.id } label: {
            HStack(spacing: 12) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .font(.title3).foregroundStyle(isSelected ? Theme.accent : .secondary)
                VStack(alignment: .leading, spacing: 2) {
                    Text(product.id == Store.annualID ? "Yearly" : "Monthly").font(.headline)
                    Text(Store.priceLine(product)).font(.subheadline).foregroundStyle(.secondary)
                }
                Spacer()
                if product.id == Store.annualID, let saving = annualSaving {
                    Text("Save \(saving)%").font(.caption.weight(.bold))
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(Theme.done.opacity(0.2), in: Capsule()).foregroundStyle(Theme.done)
                }
            }
            .padding(14)
            .background(isSelected ? Theme.accent.opacity(0.14) : Theme.card,
                        in: RoundedRectangle(cornerRadius: Theme.smallRadius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.smallRadius, style: .continuous)
                .stroke(isSelected ? Theme.accent : Theme.stroke, lineWidth: isSelected ? 2 : 1))
        }
        .buttonStyle(.plain)
    }

    /// Yearly against twelve months, in whole percent.
    private var annualSaving: Int? {
        guard let annual = store.products.first(where: { $0.id == Store.annualID }),
              let monthly = store.products.first(where: { $0.id == Store.monthlyID }), monthly.price > 0 else { return nil }
        let ratio = NSDecimalNumber(decimal: annual.price / (monthly.price * 12)).doubleValue
        let saving = Int(((1 - ratio) * 100).rounded())
        return saving > 0 ? saving : nil
    }

    private func terms(_ product: Product) -> String {
        let start = trial.map {
            "After the \($0) free trial, \(Store.priceLine(product)) is charged to your Apple ID. Cancel at least 24 hours before the trial ends and you won't be charged. "
        } ?? "\(Store.priceLine(product)) is charged to your Apple ID when you confirm. "
        return start + "The subscription renews automatically at the same price unless it is cancelled at least 24 hours before the end of the current period. Manage or cancel it any time in Settings › your name › Subscriptions."
    }

    private var links: some View {
        HStack(spacing: 16) {
            Link("Terms of Use", destination: AccountConfig.termsURL)
            Link("Privacy Policy", destination: AccountConfig.privacyURL)
            Spacer()
            Button("Restore Purchases") { restore() }.disabled(busy)
        }
        .font(.footnote)
    }

    private var havePremium: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("You have Premium", systemImage: "checkmark.seal.fill").font(.title3.bold()).foregroundStyle(Theme.done)
            if let source = entitlements.info?.source {
                Text("Your Premium is billed through \(source.billedThrough).").foregroundStyle(.secondary)
            }
            Button("Done") { Task { await model.purchased() } }.buttonStyle(.primary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }

    // ── actions ───────────────────────────────────────────────────────────

    private func buy(_ product: Product) {
        busy = true
        error = nil
        store.message = nil
        Task {
            defer { busy = false }
            do {
                if entitlements.info?.appAccountToken == nil { await entitlements.refresh() }
                guard let token = entitlements.info?.appAccountToken else { throw AccountError.offline }
                if try await store.purchase(product, appAccountToken: token) { await model.purchased() }
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    private func restore() {
        busy = true
        error = nil
        store.message = nil
        Task {
            defer { busy = false }
            do {
                try await store.restore()
                await entitlements.refresh()
                if entitlements.isPremium { await model.purchased() }
                else { error = "No App Store subscription to restore on this Apple ID." }
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
