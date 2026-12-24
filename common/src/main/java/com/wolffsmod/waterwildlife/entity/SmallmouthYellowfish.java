package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Smallmouth yellowfish, Kleinmaul-Gelbfisch, barbeau doré à petite bouche. Golden barb of the Orange and Vaal rivers. */
public class SmallmouthYellowfish extends WildFish
{
    public SmallmouthYellowfish(EntityType<? extends SmallmouthYellowfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SMALLMOUTH_YELLOWFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.smallmouth_yellowfish.";
    }
}
