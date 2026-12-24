package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic bluefin tuna, Roter Thun, thon rouge. The largest tuna, warm enough inside to hunt in cold seas. */
public class AtlanticBluefinTuna extends WildFish
{
    public AtlanticBluefinTuna(EntityType<? extends AtlanticBluefinTuna> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_BLUEFIN_TUNA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_bluefin_tuna.";
    }
}
