package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** White sturgeon, Weißer Stör, esturgeon blanc. The largest freshwater fish of North America. */
public class WhiteSturgeon extends WildFish
{
    public WhiteSturgeon(EntityType<? extends WhiteSturgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITE_STURGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.white_sturgeon.";
    }
}
