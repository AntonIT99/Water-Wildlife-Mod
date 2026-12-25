package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Warty crab, Italienischer Taschenkrebs, crabe verruqueux. A thickset crab of the uppermost rocks, with one claw stronger than the other. */
public class WartyCrab extends WildWalker
{
    public WartyCrab(EntityType<? extends WartyCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WARTY_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.warty_crab.";
    }
}
