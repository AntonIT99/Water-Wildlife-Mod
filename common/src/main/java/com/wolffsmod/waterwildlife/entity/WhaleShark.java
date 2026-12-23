package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Whale shark, Walhai, requin-baleine. The largest fish, which filters plankton and minds nobody. */
public class WhaleShark extends WildFish
{
    public WhaleShark(EntityType<? extends WhaleShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHALE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.whale_shark.";
    }
}
