package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black seabream, Streifenbrasse, dorade grise. Silver-grey; the breeding male turns nearly black. */
public class BlackSeabream extends WildFish
{
    public BlackSeabream(EntityType<? extends BlackSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_seabream.";
    }
}
