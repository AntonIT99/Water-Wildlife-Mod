package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.diving.Divers;
import net.minecraftforge.event.entity.living.LivingBreatheEvent;

import net.minecraft.world.entity.player.Player;

final class DivingEvents
{
    private DivingEvents()
    {}

    /** Whoever can breathe anyway, by a potion or a conduit, saves the air in the tank. */
    static void onBreathe(LivingBreatheEvent event)
    {
        if (event.canBreathe() || !(event.getEntity() instanceof Player player) || !Divers.breathe(player))
            return;
        event.setCanBreathe(true);
        event.setCanRefillAir(true);
    }
}
