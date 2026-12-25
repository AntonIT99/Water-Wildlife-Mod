package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Clown featherback, Tausenddollarfisch, poisson-couteau clown. Ripples its one long fin through the dusk. */
public class ClownFeatherback extends WildFish
{
    public ClownFeatherback(EntityType<? extends ClownFeatherback> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CLOWN_FEATHERBACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.clown_featherback.";
    }
}
