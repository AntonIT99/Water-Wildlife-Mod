package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Largemouth yellowfish, Großmaul-Gelbfisch, barbeau à grande bouche. The hunter among the barbs of South Africa. */
public class LargemouthYellowfish extends WildFish
{
    public LargemouthYellowfish(EntityType<? extends LargemouthYellowfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LARGEMOUTH_YELLOWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.largemouth_yellowfish.";
    }
}
