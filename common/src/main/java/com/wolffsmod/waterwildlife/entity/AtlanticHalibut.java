package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic halibut, Weißer Heilbutt, flétan de l'Atlantique. The largest flatfish. */
public class AtlanticHalibut extends WildFish
{
    public AtlanticHalibut(EntityType<? extends AtlanticHalibut> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_HALIBUT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_halibut.";
    }
}
