package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Arctic char, Wandersaibling, omble chevalier arctique. The northernmost fish of fresh water; males turn fiery red. */
public class ArcticChar extends WildFish
{
    public ArcticChar(EntityType<? extends ArcticChar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARCTIC_CHAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.arctic_char.";
    }
}
