package com.wolffsmod.waterwildlife.fishing;

import org.jetbrains.annotations.Nullable;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.projectile.FishingHook;

import java.util.HashMap;
import java.util.Map;

/** Every bobber that is out, and the {@link Bait} on it. */
public final class Angling
{
    private static final Map<FishingHook, Bait> BAITS = new HashMap<>();

    private Angling()
    {}

    /** Called after every tick of every level, so each bobber has already done what vanilla has it do. */
    public static void tick(ServerLevel level)
    {
        if (!BAITS.isEmpty())
            BAITS.keySet().removeIf(hook -> hook.isRemoved() || hook.getServer() != level.getServer());
        for (ServerPlayer player : level.players())
            if (player.fishing != null && !player.fishing.isRemoved() && player.fishing.level() == level)
                BAITS.computeIfAbsent(player.fishing, Bait::new).tick(level);
    }

    @Nullable
    public static Bait of(FishingHook hook)
    {
        return BAITS.get(hook);
    }
}
