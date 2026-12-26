package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chilean Clingfish, Chilenischer Schildfisch, Porte-écuelle du Chili. */
public class ChileanClingfish extends WildFish
{
    public ChileanClingfish(EntityType<? extends ChileanClingfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHILEAN_CLINGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chilean_clingfish.";
    }
}
