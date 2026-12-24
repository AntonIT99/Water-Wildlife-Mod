package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Largetooth sawfish, Gewöhnlicher Sägefisch, poisson-scie commun. A ray in the shape of a shark that stuns fish with its saw. */
public class LargetoothSawfish extends WildFish
{
    public LargetoothSawfish(EntityType<? extends LargetoothSawfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LARGETOOTH_SAWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.largetooth_sawfish.";
    }
}
