package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.WaterWildlife;

import net.minecraft.advancements.AdvancementHolder;
import net.minecraft.server.level.ServerPlayer;

/** This mod's own advancements, which only its code can award. */
public final class Advancements
{
    private Advancements()
    {}

    /** Does nothing if the player has it already, or if a data pack has taken the advancement away. */
    public static void award(ServerPlayer player, String name, String criterion)
    {
        AdvancementHolder advancement = player.server.getAdvancements().get(WaterWildlife.id(name));
        if (advancement != null)
            player.getAdvancements().award(advancement, criterion);
    }
}
