package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black crappie, Schwarzer Crappie, marigane noire. Speckled sunfish of weedy lakes. */
public class BlackCrappie extends WildFish
{
    public BlackCrappie(EntityType<? extends BlackCrappie> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_CRAPPIE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_crappie.";
    }
}
