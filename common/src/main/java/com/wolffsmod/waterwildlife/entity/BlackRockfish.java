package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black rockfish, Schwarzer Felsenfisch, sébaste noir. Dark schools above kelp and reefs. */
public class BlackRockfish extends WildFish
{
    public BlackRockfish(EntityType<? extends BlackRockfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_ROCKFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_rockfish.";
    }
}
