package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Harbour porpoise, Schweinswal, marsouin commun. The small, shy whale of the North Sea and the Baltic. */
public class HarbourPorpoise extends WildFish
{
    public HarbourPorpoise(EntityType<? extends HarbourPorpoise> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HARBOUR_PORPOISE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.harbour_porpoise.";
    }
}
