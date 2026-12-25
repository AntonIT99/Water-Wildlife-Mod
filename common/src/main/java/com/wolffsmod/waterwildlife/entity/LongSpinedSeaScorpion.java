package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Long-spined sea scorpion, Seebull, chabot de mer. A small ambusher of rock pools with a long spine on each cheek. */
public class LongSpinedSeaScorpion extends WildFish
{
    public LongSpinedSeaScorpion(EntityType<? extends LongSpinedSeaScorpion> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LONG_SPINED_SEA_SCORPION;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.long_spined_sea_scorpion.";
    }
}
