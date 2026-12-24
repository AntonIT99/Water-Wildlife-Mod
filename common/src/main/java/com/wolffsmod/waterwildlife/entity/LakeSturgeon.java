package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake sturgeon, Seestör, esturgeon jaune. Long-lived giant of the Great Lakes. */
public class LakeSturgeon extends WildFish
{
    public LakeSturgeon(EntityType<? extends LakeSturgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_STURGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_sturgeon.";
    }
}
