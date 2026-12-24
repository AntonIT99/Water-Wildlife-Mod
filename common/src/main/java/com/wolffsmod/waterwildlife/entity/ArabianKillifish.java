package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Arabian killifish, Arabischer Kärpfling, killi d'Arabie. Lives in hot springs, marshes and salt pools from Mesopotamia to Oman. */
public class ArabianKillifish extends WildFish
{
    public ArabianKillifish(EntityType<? extends ArabianKillifish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARABIAN_KILLIFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.arabian_killifish.";
    }
}
